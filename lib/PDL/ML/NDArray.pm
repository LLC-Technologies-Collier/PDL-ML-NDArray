package PDL::ML::NDArray;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use Scalar::Util qw(blessed refaddr);
use PDL::Lite;
use PDL::Types;
use XSLoader;
use PDL::ML::NDArray::Backend::CPU;

use overload
    '+'  => sub { my ($a, $b, $swap) = @_; $swap ? $_[0]->_binop('add', $b, 1) : $a->add($b) },
    '-'  => sub { my ($a, $b, $swap) = @_; $swap ? $a->_rsub($b) : $a->sub($b) },
    '*'  => sub { my ($a, $b, $swap) = @_; $swap ? $_[0]->_binop('mul', $b, 1) : $a->mul($b) },
    '/'  => sub { my ($a, $b, $swap) = @_; $swap ? $a->_rdiv($b) : $a->div($b) },
    'neg'=> sub { $_[0]->neg },
    '""' => sub {
        my ($self) = @_;
        return sprintf('PDL::ML::NDArray(shape=[%s], dtype=%s, device=%s, backend=%s)',
            join(',', $self->shape), $self->dtype, $self->device, $self->backend_name);
    },
    fallback => 1;

our $VERSION = '0.002';

XSLoader::load('PDL::ML::NDArray', $VERSION);

# Canonical PDL-ordered dtype enum: all ints below all floats.
my %DTYPE_INFO = (
    bool     => { id => 0, code => 6,  bits => 8,  pdl_type => 'byte' },
    u8       => { id => 1, code => 1,  bits => 8,  pdl_type => 'byte' },
    i8       => { id => 2, code => 0,  bits => 8,  pdl_type => 'sbyte' },
    i32      => { id => 3, code => 0,  bits => 32, pdl_type => 'long' },
    i64      => { id => 4, code => 0,  bits => 64, pdl_type => 'longlong' },
    fp8_e4m3 => { id => 5, code => 10, bits => 8,  pdl_type => 'byte' },
    f16      => { id => 6, code => 2,  bits => 16, pdl_type => 'ushort' },
    bf16     => { id => 7, code => 4,  bits => 16, pdl_type => 'ushort' },
    f32      => { id => 8, code => 2,  bits => 32, pdl_type => 'float' },
    f64      => { id => 9, code => 2,  bits => 64, pdl_type => 'double' },
);

my %PDL_NAME_TO_DTYPE = (
    byte     => 'u8',
    sbyte    => 'i8',
    long     => 'i32',
    longlong => 'i64',
    float    => 'f32',
    double   => 'f64',
);

sub _reject_pdl_ind {
    my ($pdl) = @_;
    if ($pdl->type == PDL::indx()) {
        croak 'PDL_IND is not supported for interchange/serialization; cast explicitly to long or longlong';
    }
    return;
}

sub has_dlpack {
    my ($class) = @_;
    croak 'PDL::ML::NDArray->has_dlpack requires class invocant'
        unless defined $class && !ref($class);
    return _has_dlpack_xs() ? 1 : 0;
}

sub to_dlpack {
    my ($self, %opts) = @_;
    croak 'to_dlpack requires a PDL::ML::NDArray instance'
        unless blessed($self) && $self->isa('PDL::ML::NDArray');
    my $pdl = (blessed($self->{_handle}) && $self->{_handle}->isa('PDL'))
        ? $self->{_handle}
        : $self->to_pdl;
    _reject_pdl_ind($pdl);
    if (!$opts{allow_bad} && $pdl->badflag && $pdl->ngood < $pdl->nelem) {
        croak 'ndarray contains BAD values; pass allow_bad => 1 to export via DLPack';
    }
    my $dtype_name = $PDL_NAME_TO_DTYPE{ $pdl->type->ioname }
        // croak 'Unsupported PDL dtype for DLPack export: ' . $pdl->type->ioname;
    my $info = $DTYPE_INFO{$dtype_name};
    my $copy_on_readonly = exists $opts{copy_on_readonly} ? $opts{copy_on_readonly} : 1;
    if ($copy_on_readonly) {
        $pdl = $pdl->copy;
    }
    # Reverse axes between PDL column-major (dim 0 fastest, e.g. (3, 2))
    # and C row-major ([2, 3]) with zero copy.
    my @pdl_dims = $pdl->dims;
    my @c_shape  = reverse @pdl_dims;
    my @c_strides;
    my $acc = 1;
    for my $s (reverse @c_shape) {
        unshift @c_strides, $acc;
        $acc *= ($s > 0 ? $s : 1);
    }
    my $dev_type = $self->{_device} =~ /^cuda/ ? 2
                 : $self->{_device} =~ /^mps/  ? 8
                 : $self->{_device} =~ /^rocm/ ? 10
                 : 1; # kDLCPU
    my $dev_id = 0;
    if ($self->{_device} =~ /:(\d+)$/) {
        $dev_id = $1 + 0;
    }
    my $owner = $self->{_handle};
    my $ptr   = $self->data_ptr;
    if ($copy_on_readonly || $dev_type == 1) {
        $pdl->make_physical;
        $owner = $pdl;
        $ptr   = unpack('J', pack('P', ${ $pdl->get_dataref }));
    }
    return _dlpack_capsule_create(
        $ptr, $dev_type, $dev_id,
        $info->{code}, $info->{bits},
        \@c_shape, \@c_strides, 0, $owner,
    );
}

sub from_dlpack {
    my ($class, $capsule, %opts) = @_;
    croak 'PDL::ML::NDArray->from_dlpack requires class invocant'
        unless defined $class && !ref($class);
    croak 'DLPackCapsule required'
        unless blessed($capsule) && $capsule->isa('PDL::ML::NDArray::DLPackCapsule');
    my $info = _dlpack_capsule_inspect($capsule);
    if ($info->{device_type} != 1) {
        croak sprintf(
            'PDL::ML::NDArray->from_dlpack: non-CPU DLPack device_type=%d cannot be copied on host CPU',
            $info->{device_type},
        );
    }
    my $device = 'cpu';
    my $pdl_type;
    if ($info->{dtype_code} == 2 && $info->{dtype_bits} == 32) {
        $pdl_type = PDL::float();
    } elsif ($info->{dtype_code} == 2 && $info->{dtype_bits} == 64) {
        $pdl_type = PDL::double();
    } elsif ($info->{dtype_code} == 0 && $info->{dtype_bits} == 32) {
        $pdl_type = PDL::long();
    } elsif ($info->{dtype_code} == 0 && $info->{dtype_bits} == 64) {
        $pdl_type = PDL::longlong();
    } elsif ($info->{dtype_code} == 1 && $info->{dtype_bits} == 8) {
        $pdl_type = PDL::byte();
    } elsif ($info->{dtype_code} == 0 && $info->{dtype_bits} == 8) {
        $pdl_type = PDL::sbyte();
    } else {
        croak sprintf('Unsupported DLPack dtype (code=%d, bits=%d)',
            $info->{dtype_code}, $info->{dtype_bits});
    }
    # Reverse C row-major [2, 3] back to PDL column-major (3, 2).
    my @pdl_dims = reverse @{ $info->{shape} };
    my $pdl = PDL->zeroes($pdl_type, @pdl_dims);
    if ($info->{data_ptr} && $pdl->nelem > 0) {
        my $nbytes = $pdl->nelem * int($info->{dtype_bits} / 8);
        my $src_str = unpack('P' . $nbytes, pack('Q', $info->{data_ptr} + $info->{byte_offset}));
        ${ $pdl->get_dataref } = $src_str;
        $pdl->upd_data;
    }
    return $class->from_pdl(
        $pdl,
        device => $device,
        (defined $opts{backend} ? (backend => $opts{backend}) : ()),
    );
}

my %BACKENDS = (
    cpu      => 'PDL::ML::NDArray::Backend::CPU',
    libtorch => 'PDL::ML::NDArray::Backend::LibTorch',
    ggml     => 'PDL::ML::NDArray::Backend::GGML',
    mlx      => 'PDL::ML::NDArray::Backend::MLX',
);

sub _try_require {
    my ($pkg) = @_;
    (my $file = "$pkg.pm") =~ s{::}{/}g;
    return 1 if $INC{$file};
    local $@;
    return eval "require $pkg; 1";
}

sub register_backend {
    my ($class, $name, $pkg) = @_;
    croak 'backend name and package required'
        unless defined $name && length $name && defined $pkg && length $pkg;
    $BACKENDS{$name} = $pkg;
    return 1;
}

sub backends {
    my ($class) = @_;
    my @avail;
    for my $name (sort keys %BACKENDS) {
        my $pkg = $BACKENDS{$name};
        next unless _try_require($pkg);
        next if $pkg->can('is_available') && !$pkg->is_available;
        push @avail, $name;
    }
    return @avail;
}

sub backend {
    my ($class, $name) = @_;
    if (defined $name && length $name) {
        my $pkg = $BACKENDS{$name} // croak "Unknown ndarray backend '$name'";
        _try_require($pkg) or croak "Ndarray backend '$name' ($pkg) is not installed";
        if ($pkg->can('is_available') && !$pkg->is_available) {
            croak "Ndarray backend '$name' ($pkg) native runtime is not available";
        }
        return $pkg;
    }
    return $BACKENDS{cpu};
}

sub _resolve_backend_for_device {
    my ($class, $device, $explicit_backend) = @_;
    return $class->backend($explicit_backend) if defined $explicit_backend && length $explicit_backend;
    $device //= 'cpu';
    return $class->backend('cpu') if $device eq 'cpu';
    if ($device =~ /^(?:cuda(?::\d+)?|mps|rocm(?::\d+)?)$/) {
        for my $cand (qw(libtorch mlx ggml)) {
            my $pkg = $BACKENDS{$cand} or next;
            next unless _try_require($pkg);
            next if $pkg->can('is_available') && !$pkg->is_available;
            return $pkg if !$pkg->can('supports_device') || $pkg->supports_device($device);
        }
        croak "No installed GPU ndarray backend supports device '$device' (install Alien::LibTorch or register a GPU backend)";
    }
    croak "Unsupported device '$device'";
}

sub _wrap {
    my ($class, %state) = @_;
    return bless \%state, $class;
}

sub from_pdl {
    my ($class, $pdl, %opts) = @_;
    croak 'PDL ndarray required' unless defined $pdl && blessed($pdl) && $pdl->isa('PDL');
    _reject_pdl_ind($pdl);
    my $device  = $opts{device} // 'cpu';
    my $backend = $class->_resolve_backend_for_device($device, $opts{backend});
    my $handle  = $backend->from_pdl($pdl, device => $device);
    return $class->_wrap(
        _backend      => $backend,
        _backend_name => $backend->name,
        _handle       => $handle,
        _device       => $device,
        _req_grad     => $opts{requires_grad} ? 1 : 0,
        _grad         => undef,
        _parents      => [],
        _backward_fn  => undef,
    );
}

sub zeros {
    my ($class, $shape, %opts) = @_;
    croak 'shape arrayref required' unless ref($shape) eq 'ARRAY' && @$shape;
    my $dtype = $opts{dtype} // 'float';
    my $pdl   = PDL->zeroes(PDL::Type->new($dtype), @$shape);
    return $class->from_pdl($pdl, %opts);
}

sub ones {
    my ($class, $shape, %opts) = @_;
    croak 'shape arrayref required' unless ref($shape) eq 'ARRAY' && @$shape;
    my $dtype = $opts{dtype} // 'float';
    my $pdl   = PDL->ones(PDL::Type->new($dtype), @$shape);
    return $class->from_pdl($pdl, %opts);
}

sub randn {
    my ($class, $shape, %opts) = @_;
    croak 'shape arrayref required' unless ref($shape) eq 'ARRAY' && @$shape;
    my $dtype = $opts{dtype} // 'float';
    my $pdl   = PDL->grandom(PDL::Type->new($dtype), @$shape)->sever;
    return $class->from_pdl($pdl, %opts);
}

sub device        { $_[0]->{_device} }
sub backend_name  { $_[0]->{_backend_name} }
sub requires_grad { $_[0]->{_req_grad} }
sub grad          { $_[0]->{_grad} }
sub shape {
    my @s = $_[0]->{_backend}->shape($_[0]->{_handle});
    return (@s == 1 && ref($s[0]) eq 'ARRAY') ? @{ $s[0] } : @s;
}
sub dtype         { $_[0]->{_backend}->dtype($_[0]->{_handle}) }
sub ndims {
    my @s = $_[0]->shape;
    return (@s == 1 && ref($s[0]) eq 'ARRAY') ? scalar(@{ $s[0] }) : scalar(@s);
}
sub nelem         { $_[0]->{_backend}->nelem($_[0]->{_handle}) }
sub data_ptr      { $_[0]->{_backend}->data_ptr($_[0]->{_handle}) }

sub to_pdl {
    my ($self) = @_;
    return $self->{_backend}->to_pdl($self->{_handle});
}

sub to {
    my ($self, $target_device, %opts) = @_;
    croak 'target device required' unless defined $target_device && length $target_device;
    return $self if $target_device eq $self->{_device} && !defined $opts{backend};
    my $pdl = $self->to_pdl;
    return ref($self)->from_pdl(
        $pdl,
        device        => $target_device,
        requires_grad => $self->{_req_grad},
        (defined $opts{backend} ? (backend => $opts{backend}) : ()),
    );
}

sub detach {
    my ($self) = @_;
    return ref($self)->_wrap(
        _backend      => $self->{_backend},
        _backend_name => $self->{_backend_name},
        _handle       => $self->{_backend}->clone($self->{_handle}),
        _device       => $self->{_device},
        _req_grad     => 0,
        _grad         => undef,
        _parents      => [],
        _backward_fn  => undef,
    );
}

sub zero_grad {
    my ($self) = @_;
    $self->{_grad} = undef;
    return $self;
}

sub _coerce_other {
    my ($self, $other) = @_;
    if (blessed($other) && $other->isa('PDL::ML::NDArray')) {
        croak "Device mismatch: '$self->{_device}' vs '$other->{_device}'"
            if $self->{_device} ne $other->{_device};
        return $other;
    }
    my $pdl = (blessed($other) && $other->isa('PDL')) ? $other : PDL::float([$other])->squeeze;
    return ref($self)->from_pdl($pdl, device => $self->{_device}, backend => $self->{_backend_name});
}

sub _make_op_result {
    my ($self, $handle, $parents, $backward_fn) = @_;
    my $need_grad = 0;
    for my $p (@$parents) {
        $need_grad = 1 if $p->{_req_grad};
    }
    return ref($self)->_wrap(
        _backend      => $self->{_backend},
        _backend_name => $self->{_backend_name},
        _handle       => $handle,
        _device       => $self->{_device},
        _req_grad     => $need_grad,
        _grad         => undef,
        _parents      => ($need_grad ? $parents : []),
        _backward_fn  => ($need_grad ? $backward_fn : undef),
    );
}

sub _binop {
    my ($self, $op, $other, $swap) = @_;
    my $rhs = $self->_coerce_other($other);
    my ($a, $b) = $swap ? ($rhs, $self) : ($self, $rhs);
    my ($out_h, $bwd) = $a->{_backend}->binop($op, $a->{_handle}, $b->{_handle});
    return $a->_make_op_result($out_h, [ $a, $b ], $bwd);
}

sub add  { $_[0]->_binop('add', $_[1], 0) }
sub sub  { $_[0]->_binop('sub', $_[1], 0) }
sub mul  { $_[0]->_binop('mul', $_[1], 0) }
sub div  { $_[0]->_binop('div', $_[1], 0) }
sub _rsub { $_[0]->_binop('sub', $_[1], 1) }
sub _rdiv { $_[0]->_binop('div', $_[1], 1) }

sub neg {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->unary('neg', $self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub matmul {
    my ($self, $other) = @_;
    my $rhs = $self->_coerce_other($other);
    my ($out_h, $bwd) = $self->{_backend}->matmul($self->{_handle}, $rhs->{_handle});
    return $self->_make_op_result($out_h, [ $self, $rhs ], $bwd);
}

sub transpose {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->transpose($self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub reshape {
    my ($self, @dims) = @_;
    my ($out_h, $bwd) = $self->{_backend}->reshape($self->{_handle}, \@dims);
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub sum {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->reduce('sum', $self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub mean {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->reduce('mean', $self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub max    { $_[0]->_make_op_result(($_[0]->{_backend}->reduce('max', $_[0]->{_handle}))[0], [], undef) }
sub min    { $_[0]->_make_op_result(($_[0]->{_backend}->reduce('min', $_[0]->{_handle}))[0], [], undef) }
sub argmax { $_[0]->{_backend}->argmax($_[0]->{_handle}) }

sub relu {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->unary('relu', $self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub sigmoid {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->unary('sigmoid', $self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub gelu {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->unary('gelu', $self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub silu {
    my ($self) = @_;
    my ($out_h, $bwd) = $self->{_backend}->unary('silu', $self->{_handle});
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub softmax {
    my ($self, $dim) = @_;
    $dim //= 0;
    my ($out_h, $bwd) = $self->{_backend}->softmax($self->{_handle}, $dim);
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub layer_norm {
    my ($self, %opts) = @_;
    my $eps = $opts{eps} // 1e-5;
    my ($out_h, $bwd) = $self->{_backend}->layer_norm($self->{_handle}, $eps);
    return $self->_make_op_result($out_h, [ $self ], $bwd);
}

sub backward {
    my ($self, $grad_out) = @_;
    croak 'Cannot call backward() on an ndarray with requires_grad == 0'
        unless $self->{_req_grad};

    my $seed = defined $grad_out
        ? $self->_coerce_other($grad_out)->{_handle}
        : $self->{_backend}->ones_like($self->{_handle});

    # Topological sort of autograd graph
    my (@topo, %visited);
    my $visit;
    $visit = sub {
        my ($node) = @_;
        my $id = refaddr($node);
        return if $visited{$id}++;
        for my $p (@{ $node->{_parents} }) {
            $visit->($p);
        }
        push @topo, $node;
    };
    $visit->($self);

    my %grads = ( refaddr($self) => $seed );
    for my $node (reverse @topo) {
        my $g = $grads{ refaddr($node) };
        next unless defined $g;
        if ($node->{_req_grad} && !@{ $node->{_parents} }) {
            if (defined $node->{_grad}) {
                my ($sum_h) = $node->{_backend}->binop('add', $node->{_grad}->{_handle}, $g);
                $node->{_grad} = ref($self)->_wrap(
                    _backend      => $node->{_backend},
                    _backend_name => $node->{_backend_name},
                    _handle       => $sum_h,
                    _device       => $node->{_device},
                    _req_grad     => 0,
                    _parents      => [],
                );
            } else {
                $node->{_grad} = ref($self)->_wrap(
                    _backend      => $node->{_backend},
                    _backend_name => $node->{_backend_name},
                    _handle       => $g,
                    _device       => $node->{_device},
                    _req_grad     => 0,
                    _parents      => [],
                );
            }
        }
        next unless $node->{_backward_fn};
        my @parent_grads = $node->{_backward_fn}->($g);
        my $parents      = $node->{_parents};
        for my $i (0 .. $#$parents) {
            my $p  = $parents->[$i];
            my $pg = $parent_grads[$i];
            next unless defined $pg && $p->{_req_grad};
            my $pid = refaddr($p);
            if (exists $grads{$pid}) {
                my ($sum_h) = $p->{_backend}->binop('add', $grads{$pid}, $pg);
                $grads{$pid} = $sum_h;
            } else {
                $grads{$pid} = $pg;
            }
        }
    }
    return 1;
}

1;

__END__

=encoding utf8

=head1 NAME

PDL::ML::NDArray - Device-resident ndarray with PDL interop, autograd, and pluggable GPU backends

=head1 SYNOPSIS

    use PDL::LiteF;
    use PDL::ML::NDArray;

    my $x = PDL::ML::NDArray->from_pdl(float([[1, 2], [3, 4]]), device => 'cpu');
    my $w = PDL::ML::NDArray->from_pdl(float([[5, 6], [7, 8]]), requires_grad => 1);
    my $loss = $x->matmul($w)->relu->sum;
    $loss->backward;
    my $dw_pdl = $w->grad->to_pdl;

=head1 DESCRIPTION

C<PDL::ML::NDArray> provides a device-resident ndarray that converts
to and from L<PDL> ndarrays (C<from_pdl>, C<to_pdl>, C<to($device)>, C<data_ptr>)
with pluggable backends:

=over 4

=item * C<cpu> (L<PDL::ML::NDArray::Backend::CPU>) — pure-PDL backend with reverse-mode autograd, always available.

=item * C<libtorch> (L<PDL::ML::NDArray::Backend::LibTorch>) — optional
C<at::Tensor> backend slot for CUDA and Apple Silicon MPS via
L<Alien::LibTorch>. It stores ndarrays and moves them between devices, but has
no arithmetic, reductions, activations, or C<backward>.

=item * C<ggml> / C<mlx> — extension slots registerable via C<register_backend>.

=back

=head1 PURPOSE AND LONG-TERM DESIGN

This module exists strictly to bridge two capabilities that core L<PDL> does
not yet provide natively:

=over 4

=item 1. B<Device residency:> Keeping ndarrays in GPU VRAM (CUDA, MPS, ROCm)
across a chain of operations without round-tripping to host RAM on
every step.

=item 2. B<Reverse-mode autograd:> A lightweight compute tape
(C<requires_grad>, C<backward>, C<grad>) so training and LoRA fine-tuning
loops (forward -E<gt> loss -E<gt> backward -E<gt> AdamW step) run with the
same Perl code across CPU and GPU backends.

=back

The CPU backend is intentionally kept wafer-thin over real L<PDL> operations.
B<This module is designed to fade away and become irrelevant as core L<PDL>
gains native device-backed ndarrays and/or autograd support.>

=head1 STATUS

This module is experimental; its API (including PGS-style external backend
drivers) may change. Of the backends named above, only C<cpu> implements the
operations and autograd today.

=head1 METHODS

Shapes and dimension numbers are in PDL order: dimension 0 varies fastest.

The operators C<+>, C<->, C<*>, C</>, and unary minus call L</add>, L</sub>,
L</mul>, L</div>, and L</neg>. An ndarray used as a string gives its shape,
dtype, device, and backend.

The operations from L</add> to L</layer_norm> need a backend that implements
them. They die with Perl's "Can't locate object method" error if it does not.
Each returns a new ndarray unless its text says otherwise. The result has
C<requires_grad> set if any operand has it.

=head2 from_pdl

=for ref

Make a device-resident copy of a PDL ndarray.

=for usage

    my $x = PDL::ML::NDArray->from_pdl($pdl,
        device        => 'cpu',
        backend       => 'cpu',
        requires_grad => 1,
    );

C<device> is C<cpu> (the default), C<cuda>, C<cuda:N>, C<mps>, C<rocm>, or
C<rocm:N>. Without C<backend>, C<cpu> uses the C<cpu> backend, and a GPU device
uses the first installed one of C<libtorch>, C<mlx>, and C<ggml> that supports
it. C<requires_grad> is off by default.

Dies if the argument is not a PDL ndarray, if its type is C<indx>, or if the
device or backend is unknown or not installed.

=head2 zeros

=for ref

Make an ndarray filled with zeros.

=for usage

    my $x = PDL::ML::NDArray->zeros([3, 2], dtype => 'double');

The shape is an array reference with at least one dimension. C<dtype> is the
name of a PDL type, C<float> by default. The other options are those of
L</from_pdl>.

=head2 ones

=for ref

Make an ndarray filled with ones.

=for usage

    my $x = PDL::ML::NDArray->ones([3, 2], dtype => 'double');

The arguments are those of L</zeros>.

=head2 randn

=for ref

Make an ndarray of random numbers from the standard normal distribution.

=for usage

    my $w = PDL::ML::NDArray->randn([3, 2], requires_grad => 1);

The arguments are those of L</zeros>. The numbers come from PDL's C<grandom>,
for every backend.

=head2 to_pdl

=for ref

Copy the values into a PDL ndarray in host memory.

=for usage

    my $pdl = $x->to_pdl;

=head2 to

=for ref

Move an ndarray to another device or backend.

=for usage

    my $gpu = $x->to('cuda');
    my $y   = $x->to('cpu', backend => 'libtorch');

Returns the same object if the device name is unchanged and no C<backend> is
given. Otherwise it copies through host memory. The copy keeps
C<requires_grad>, but is not connected to the original in the autograd graph.
Dies if no device is given.

=head2 detach

=for ref

Copy an ndarray without its autograd history.

=for usage

    my $y = $x->detach;

The copy has C<requires_grad> off and no gradient.

=head2 device

=for ref

Name of the device, as it was given to the constructor.

=for usage

    my $device = $x->device;

=head2 backend_name

=for ref

Name that the backend gives itself, such as C<cpu>.

=for usage

    my $name = $x->backend_name;

This can differ from the name under which it was registered.

=head2 shape

=for ref

List of the dimensions, in PDL order.

=for usage

    my @dims = $x->shape;

=head2 dtype

=for ref

Name of the element type, as the backend reports it.

=for usage

    my $dtype = $x->dtype;

The C<cpu> backend returns the PDL type name, such as C<float>.

=head2 ndims

=for ref

Number of dimensions.

=for usage

    my $n = $x->ndims;

=head2 nelem

=for ref

Number of elements.

=for usage

    my $n = $x->nelem;

=head2 data_ptr

=for ref

Address of the first element, as an integer.

=for usage

    my $address = $x->data_ptr;

For an ndarray on a GPU this is a device address. It is valid only while the
ndarray exists.

=head2 requires_grad

=for ref

Tell whether gradients are recorded for this ndarray.

=for usage

    my $flag = $x->requires_grad;

Returns 1 or 0. It cannot be used to change the setting: use the
C<requires_grad> option of the constructor.

=head2 grad

=for ref

Gradient accumulated by L</backward>.

=for usage

    my $grad = $x->grad;

Returns a C<PDL::ML::NDArray>, or C<undef> if there is none. Only ndarrays made
by a constructor with C<requires_grad> get a gradient. Results of operations
do not.

=head2 zero_grad

=for ref

Remove the accumulated gradient.

=for usage

    $x->zero_grad;

L</grad> then returns C<undef>. Returns the ndarray.

=head2 backward

=for ref

Compute gradients by reverse-mode autograd.

=for usage

    $loss->backward;
    $y->backward($seed);

Adds the gradient to L</grad> of each ndarray with C<requires_grad> that this
one was computed from. The seed is the gradient of the output. It is all ones
by default, so an output with several elements acts as if it were summed.
The shape of a given seed is not checked. Returns 1.

With the C<cpu> backend, no gradient passes back through L</gelu>,
L</softmax>, or L</layer_norm>, and there is no error or warning. L</max> and
L</min> have no gradient either.

Dies if C<requires_grad> is off.

=head2 add

=for ref

Elementwise sum. Also C<$x + $y>.

=for usage

    my $sum = $x->add($y);

C<$y> is a C<PDL::ML::NDArray>, a PDL ndarray, or a number. A number becomes a
C<float>. With the C<cpu> backend, shapes broadcast by the rules of PDL. Dies
if the two ndarrays are on different devices.

=head2 sub

=for ref

Elementwise difference. Also C<$x - $y>.

=for usage

    my $difference = $x->sub($y);

The operand is as for L</add>.

=head2 mul

=for ref

Elementwise product. Also C<$x * $y>.

=for usage

    my $product = $x->mul($y);

The operand is as for L</add>.

=head2 div

=for ref

Elementwise quotient. Also C<$x / $y>.

=for usage

    my $quotient = $x->div($y);

The operand is as for L</add>.

=head2 neg

=for ref

Elementwise negation. Also C<-$x>.

=for usage

    my $y = $x->neg;

=head2 matmul

=for ref

Matrix product, as PDL's C<x> operator.

=for usage

    my $product = $x->matmul($y);

For dimensions (k, n) and (m, k) the result has dimensions (m, n). The C<cpu>
backend dies unless both ndarrays have two dimensions.

=head2 transpose

=for ref

Swap the two dimensions of a matrix.

=for usage

    my $y = $x->transpose;

The C<cpu> backend dies unless the ndarray has two dimensions.

=head2 reshape

=for ref

Copy with other dimensions.

=for usage

    my $y = $x->reshape(6, 2);

The dimensions are a list in PDL order. The C<cpu> backend uses PDL's
C<reshape>, which pads or truncates the data if the number of elements differs.

=head2 sum

=for ref

Sum of all elements, as an ndarray with one element.

=for usage

    my $total = $x->sum;

=head2 mean

=for ref

Mean of all elements, as an ndarray with one element.

=for usage

    my $mean = $x->mean;

=head2 max

=for ref

Largest element, as an ndarray with one element.

=for usage

    my $largest = $x->max;

The result has C<requires_grad> off.

=head2 min

=for ref

Smallest element, as an ndarray with one element.

=for usage

    my $smallest = $x->min;

The result has C<requires_grad> off.

=head2 argmax

=for ref

Index of the largest element, as a Perl number.

=for usage

    my $index = $x->argmax;

The index is into the flattened ndarray, with dimension 0 fastest.

=head2 relu

=for ref

Replace negative elements with 0.

=for usage

    my $y = $x->relu;

=head2 sigmoid

=for ref

Logistic function, C<1 / (1 + exp(-x))>.

=for usage

    my $y = $x->sigmoid;

The C<cpu> backend computes it in C<float>.

=head2 gelu

=for ref

Gaussian error linear unit.

=for usage

    my $y = $x->gelu;

The C<cpu> backend uses the tanh approximation, computes in C<float>, and has
no gradient. See L<PDL::ML::NDArray::Backend::CPU/unary> for its range.

=head2 silu

=for ref

Sigmoid linear unit, C<x * sigmoid(x)>.

=for usage

    my $y = $x->silu;

The C<cpu> backend computes it in C<float>.

=head2 softmax

=for ref

Scale values to positive numbers that sum to 1 along one dimension.

=for usage

    my $p = $x->softmax($dim);

C<$dim> is a PDL dimension, 0 by default. A negative number counts from the
last dimension. The C<cpu> backend computes in C<float>, has no gradient, and
dies if the dimension does not exist.

=head2 layer_norm

=for ref

Normalize to mean 0 and variance 1 along dimension 0.

=for usage

    my $y = $x->layer_norm(eps => 1e-5);

C<eps> is added to the variance, and is 1e-5 by default. There is no learned
scale or bias. The C<cpu> backend computes in C<float> and has no gradient.

=head2 has_dlpack

=for ref

Tell whether DLPack exchange is compiled in.

=for usage

    my $flag = PDL::ML::NDArray->has_dlpack;

Always returns 1 in this version. Dies if called on an object.

=head2 to_dlpack

=for ref

Export an ndarray as a DLPack capsule.

=for usage

    my $capsule = $x->to_dlpack(copy_on_readonly => 0, allow_bad => 1);

Returns a C<PDL::ML::NDArray::DLPackCapsule>, which holds a
C<DLManagedTensor> and frees it when destroyed. The shape in the capsule is in
C order, the reverse of L</shape>. The elements are not moved.

C<copy_on_readonly> is 1 by default, and the capsule then has its own copy of
the data, in host memory. With 0, a capsule from the C<cpu> backend shares
memory with the ndarray. Use 0 for an ndarray on a GPU: the default labels the
host copy with the GPU device, so its address is wrong for that device.

Dies if the type is not C<byte>, C<sbyte>, C<long>, C<longlong>, C<float>, or
C<double>. Dies if there are BAD values, unless C<allow_bad> is true. They are
then exported as ordinary numbers.

=head2 from_dlpack

=for ref

Make an ndarray from a copy of the data in a DLPack capsule.

=for usage

    my $x = PDL::ML::NDArray->from_dlpack($capsule, backend => 'cpu');

The shape is reversed into PDL order. The result is on the C<cpu> device, and
the capsule stays usable. C<backend> is the only option.

The strides in the capsule are ignored, so the data must be contiguous and in C
order. Dies if the capsule is not on the CPU, or if its type is not one that
L</to_dlpack> exports.

=head2 register_backend

=for ref

Register a backend class under a name.

=for usage

    PDL::ML::NDArray->register_backend('mygpu', 'My::NDArray::Backend');

The class is loaded when it is first needed. An existing backend of the same
name is replaced. A backend with a new name is used only if it is asked for
with the C<backend> option. Returns 1. Dies if either argument is empty.

L<PDL::ML::NDArray::Backend::CPU> shows the methods that a backend provides.

=head2 backends

=for ref

Sorted list of the names of the backends that can be used.

=for usage

    my @names = PDL::ML::NDArray->backends;

This loads each registered class, and leaves out those that do not load or say
that they are not available.

=head2 backend

=for ref

Find the class of a backend.

=for usage

    my $class = PDL::ML::NDArray->backend('libtorch');

Loads the class and returns its name. Returns the C<cpu> backend if no name is
given. Dies if the backend is unknown, not installed, or not available.

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
