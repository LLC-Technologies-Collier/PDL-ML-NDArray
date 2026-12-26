package PDL::ML::NDArray::Backend::CPU;

use 5.016;
use strict;
use warnings;
use constant GELU_SQRT_2_OVER_PI => sqrt(2.0 / 3.14159265358979323846);
use Carp qw(croak);
use PDL::Lite;

our $VERSION = '0.002';

sub name            { 'cpu' }
sub is_available    { 1 }
sub supports_device { $_[1] eq 'cpu' }

sub from_pdl {
    my ($class, $pdl, %opts) = @_;
    return $pdl->copy->sever;
}

sub to_pdl    { $_[1]->copy->sever }
sub clone     { $_[1]->copy->sever }
sub shape     { $_[1]->dims }
sub dtype     { $_[1]->type->ioname }
sub nelem     { $_[1]->nelem }
sub ones_like { PDL->ones($_[1]->type, $_[1]->dims) }

sub data_ptr {
    my ($class, $h) = @_;
    $h->make_physical;
    return $h->address_data;
}

# Reduce broadcasted gradient back to target shape
sub _unbroadcast {
    my ($g, $target) = @_;
    my @td = $target->dims;
    my @gd = $g->dims;
    return $g if scalar(@td) == scalar(@gd) && !grep { $td[$_] != $gd[$_] } (0 .. $#td);

    if (@td == 0) {
        return $g->sum->sever;
    }
    my $cur = $g;
    while ($cur->ndims > scalar(@td)) {
        $cur = $cur->mv($cur->ndims - 1, 0)->sumover;
    }
    for my $i (0 .. $#td) {
        if ($td[$i] == 1 && $cur->dim($i) > 1) {
            $cur = $cur->mv($i, 0)->sumover->dummy($i, 1);
        }
    }
    return $cur->sever;
}

sub binop {
    my ($class, $op, $a, $b) = @_;
    if ($op eq 'add') {
        my $out = ($a + $b)->sever;
        return ($out, sub {
            my ($g) = @_;
            return (_unbroadcast($g, $a), _unbroadcast($g, $b));
        });
    }
    if ($op eq 'sub') {
        my $out = ($a - $b)->sever;
        return ($out, sub {
            my ($g) = @_;
            return (_unbroadcast($g, $a), _unbroadcast(-$g, $b));
        });
    }
    if ($op eq 'mul') {
        my $out = ($a * $b)->sever;
        return ($out, sub {
            my ($g) = @_;
            return (_unbroadcast($g * $b, $a), _unbroadcast($g * $a, $b));
        });
    }
    if ($op eq 'div') {
        my $out = ($a / $b)->sever;
        return ($out, sub {
            my ($g) = @_;
            return (_unbroadcast($g / $b, $a), _unbroadcast(-$g * $a / ($b * $b), $b));
        });
    }
    croak "Unsupported binary op '$op'";
}

sub unary {
    my ($class, $op, $a) = @_;
    if ($op eq 'neg') {
        return ((-$a)->sever, sub { return ((-$_[0])->sever) });
    }
    if ($op eq 'relu') {
        my $mask = ($a > 0);
        my $out  = ($a * $mask)->sever;
        return ($out, sub { return (($_[0] * $mask)->sever) });
    }
    if ($op eq 'sigmoid') {
        my $out = (1.0 / (1.0 + exp(-$a->float)))->sever;
        return ($out, sub { return (($_[0] * $out * (1.0 - $out))->sever) });
    }
    if ($op eq 'gelu') {
        my $x = $a->float;
        my $u = GELU_SQRT_2_OVER_PI * ($x + 0.044715 * ($x ** 3));
        my $t = (exp(2.0 * $u) - 1.0) / (exp(2.0 * $u) + 1.0);
        my $out = (0.5 * $x * (1.0 + $t))->sever;
        return ($out, undef);
    }
    if ($op eq 'silu') {
        my $x   = $a->float;
        my $sig = 1.0 / (1.0 + exp(-$x));
        my $out = ($x * $sig)->sever;
        return ($out, sub {
            my ($g) = @_;
            my $dsilu = $sig * (1.0 + $x * (1.0 - $sig));
            return (($g * $dsilu)->sever);
        });
    }
    croak "Unsupported unary op '$op'";
}

sub matmul {
    my ($class, $a, $b) = @_;
    croak 'matmul requires 2-D ndarrays' unless $a->ndims == 2 && $b->ndims == 2;
    my $out = ($a x $b)->sever;
    return ($out, sub {
        my ($g) = @_;
        my $ga = ($g x $b->transpose)->sever;
        my $gb = ($a->transpose x $g)->sever;
        return ($ga, $gb);
    });
}

sub transpose {
    my ($class, $a) = @_;
    croak 'transpose requires 2-D ndarray' unless $a->ndims == 2;
    return ($a->transpose->sever, sub { return ($_[0]->transpose->sever) });
}

sub reshape {
    my ($class, $a, $dims) = @_;
    my @orig = $a->dims;
    return ($a->copy->reshape(@$dims)->sever, sub { return ($_[0]->copy->reshape(@orig)->sever) });
}

sub reduce {
    my ($class, $op, $a) = @_;
    if ($op eq 'sum') {
        return ($a->sum->sever, sub {
            my ($g) = @_;
            return ((PDL->ones($a->type, $a->dims) * $g)->sever);
        });
    }
    if ($op eq 'mean') {
        my $n = $a->nelem || 1;
        return ($a->avg->sever, sub {
            my ($g) = @_;
            return ((PDL->ones($a->type, $a->dims) * ($g / $n))->sever);
        });
    }
    if ($op eq 'max') { return ($a->max->sever, undef); }
    if ($op eq 'min') { return ($a->min->sever, undef); }
    croak "Unsupported reduction '$op'";
}

sub argmax {
    my ($class, $a) = @_;
    return $a->flat->maximum_ind->sclr;
}

sub softmax {
    my ($class, $a, $dim) = @_;
    my $nd = $a->ndims;
    $dim += $nd if $dim < 0;
    croak "softmax dim $dim out of range for $nd-D ndarray" if $dim < 0 || $dim >= $nd;
    my $moved = ($dim == 0) ? $a->float : $a->float->mv($dim, 0);
    my $m     = $moved->maximum->dummy(0, 1);
    my $ex    = exp($moved - $m);
    my $sm    = $ex / $ex->sumover->dummy(0, 1);
    my $out   = ($dim == 0) ? $sm->sever : $sm->mv(0, $dim)->sever;
    return ($out, undef);
}

sub layer_norm {
    my ($class, $a, $eps) = @_;
    my $x    = $a->float;
    my $mean = $x->average->dummy(0, 1);
    my $diff = $x - $mean;
    my $var  = ($diff * $diff)->average->dummy(0, 1);
    my $out  = ($diff / sqrt($var + $eps))->sever;
    return ($out, undef);
}

1;

__END__

=head1 NAME

PDL::ML::NDArray::Backend::CPU - Pure-PDL CPU backend with reverse-mode autograd

=head1 DESCRIPTION

The C<cpu> backend of L<PDL::ML::NDArray>, which calls these methods. Programs
normally use that class instead.

=head1 METHODS

All methods are class methods. A handle, written C<$h> below, is a plain PDL
ndarray. Dimensions are in PDL order.

L</binop>, L</unary>, L</matmul>, L</transpose>, L</reshape>, L</reduce>,
L</softmax>, and L</layer_norm> return a pair: the new handle, and a code
reference for the backward pass. The code takes the gradient of the output and
returns the gradient of each input. It is C<undef> if the operation has no
gradient here.

=head2 name

=for ref

Name of the backend, C<cpu>.

=for usage

    my $name = PDL::ML::NDArray::Backend::CPU->name;

=head2 is_available

=for ref

Tell whether the backend can be used. Always 1.

=for usage

    my $flag = PDL::ML::NDArray::Backend::CPU->is_available;

=head2 supports_device

=for ref

Tell whether the backend supports a device.

=for usage

    my $flag = PDL::ML::NDArray::Backend::CPU->supports_device($device);

True only for C<cpu>.

=head2 from_pdl

=for ref

Make a handle from a copy of a PDL ndarray.

=for usage

    my $h = PDL::ML::NDArray::Backend::CPU->from_pdl($pdl);

Options are accepted and ignored.

=head2 to_pdl

=for ref

Copy a handle into a new PDL ndarray.

=for usage

    my $pdl = PDL::ML::NDArray::Backend::CPU->to_pdl($h);

=head2 clone

=for ref

Copy a handle.

=for usage

    my $copy = PDL::ML::NDArray::Backend::CPU->clone($h);

=head2 shape

=for ref

List of the dimensions.

=for usage

    my @dims = PDL::ML::NDArray::Backend::CPU->shape($h);

=head2 dtype

=for ref

Name of the PDL type, such as C<float>.

=for usage

    my $dtype = PDL::ML::NDArray::Backend::CPU->dtype($h);

=head2 nelem

=for ref

Number of elements.

=for usage

    my $n = PDL::ML::NDArray::Backend::CPU->nelem($h);

=head2 ones_like

=for ref

Make a handle of ones with the same type and dimensions.

=for usage

    my $ones = PDL::ML::NDArray::Backend::CPU->ones_like($h);

=head2 data_ptr

=for ref

Address of the first element, as an integer.

=for usage

    my $address = PDL::ML::NDArray::Backend::CPU->data_ptr($h);

=head2 binop

=for ref

Elementwise arithmetic on two handles.

=for usage

    my ($out, $backward) =
        PDL::ML::NDArray::Backend::CPU->binop('add', $h1, $h2);

The operation is C<add>, C<sub>, C<mul>, or C<div>. The handles broadcast by
the rules of PDL, and the backward code sums each gradient back to the shape of
its input. Dies for any other operation.

=head2 unary

=for ref

Elementwise function of one handle.

=for usage

    my ($out, $backward) =
        PDL::ML::NDArray::Backend::CPU->unary('relu', $h);

The operation is C<neg>, C<relu>, C<sigmoid>, C<gelu>, or C<silu>. The last
three convert the input to C<float>. Dies for any other operation.

C<gelu> is the tanh approximation, and has no gradient. It returns NaN for
large positive input, above about 10, because an intermediate value overflows.

=head2 matmul

=for ref

Matrix product, with PDL's C<x> operator.

=for usage

    my ($out, $backward) =
        PDL::ML::NDArray::Backend::CPU->matmul($h1, $h2);

Dies unless both handles have two dimensions.

=head2 transpose

=for ref

Swap the two dimensions of a matrix.

=for usage

    my ($out, $backward) =
        PDL::ML::NDArray::Backend::CPU->transpose($h);

Dies unless the handle has two dimensions.

=head2 reshape

=for ref

Copy a handle with other dimensions.

=for usage

    my ($out, $backward) =
        PDL::ML::NDArray::Backend::CPU->reshape($h, [6, 2]);

The dimensions are an array reference. PDL's C<reshape> pads or truncates the
data if the number of elements differs.

=head2 reduce

=for ref

Reduce all elements to one value.

=for usage

    my ($out, $backward) =
        PDL::ML::NDArray::Backend::CPU->reduce('sum', $h);

The operation is C<sum>, C<mean>, C<max>, or C<min>. C<max> and C<min> have no
gradient. Dies for any other operation.

=head2 argmax

=for ref

Index of the largest element in the flattened handle, as a Perl number.

=for usage

    my $index = PDL::ML::NDArray::Backend::CPU->argmax($h);

=head2 softmax

=for ref

Softmax along one dimension, in C<float>.

=for usage

    my ($out) = PDL::ML::NDArray::Backend::CPU->softmax($h, $dim);

The dimension is required, and a negative number counts from the last one. The
largest value is subtracted first, so large input does not overflow. There is
no gradient. Dies if the dimension does not exist.

=head2 layer_norm

=for ref

Normalize to mean 0 and variance 1 along dimension 0, in C<float>.

=for usage

    my ($out) = PDL::ML::NDArray::Backend::CPU->layer_norm($h, $eps);

C<$eps> is added to the variance and is required. There is no gradient.

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
