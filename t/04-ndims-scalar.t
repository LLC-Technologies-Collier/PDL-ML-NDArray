use strict;
use warnings;
use Test::More;
use PDL::LiteF;
use PDL::ML::NDArray;

{
    package MockBackend::ArrayRefShape;
    sub name         { return 'mock_aref' }
    sub is_available { return 1 }
    sub from_pdl {
        my ($class, $pdl, %opts) = @_;
        return { dims => [ $pdl->dims ], dtype => $pdl->type->ioname, nelem => $pdl->nelem };
    }
    sub shape    { return $_[1]->{dims} }
    sub dtype    { return $_[1]->{dtype} }
    sub nelem    { return $_[1]->{nelem} }
    sub data_ptr { return 0 }
    sub to_pdl   { return PDL->zeroes(PDL::float(), @{ $_[1]->{dims} }) }
}

{
    package MockBackend::ListShape;
    sub name         { return 'mock_list' }
    sub is_available { return 1 }
    sub from_pdl {
        my ($class, $pdl, %opts) = @_;
        return { dims => [ $pdl->dims ], dtype => $pdl->type->ioname, nelem => $pdl->nelem };
    }
    sub shape    { return @{ $_[1]->{dims} } }
    sub dtype    { return $_[1]->{dtype} }
    sub nelem    { return $_[1]->{nelem} }
    sub data_ptr { return 0 }
    sub to_pdl   { return PDL->zeroes(PDL::float(), @{ $_[1]->{dims} }) }
}

{
    package MockNDArray::ArrayRefShapeSubclass;
    our @ISA = ('PDL::ML::NDArray');
    sub shape { return [ 2, 3, 4 ] }
}

$INC{'MockBackend/ArrayRefShape.pm'} = 1;
$INC{'MockBackend/ListShape.pm'}     = 1;
PDL::ML::NDArray->register_backend('mock_aref', 'MockBackend::ArrayRefShape');
PDL::ML::NDArray->register_backend('mock_list', 'MockBackend::ListShape');

subtest 'backend returning arrayref from shape()' => sub {
    my $x2d = PDL::ML::NDArray->from_pdl(zeroes(float, 3, 4), backend => 'mock_aref');
    my @s   = $x2d->shape;
    is_deeply(\@s, [ 3, 4 ], 'shape() flattens arrayref to list');
    is($x2d->ndims, 2, 'ndims() returns integer 2, not arrayref');
    ok(!ref($x2d->ndims), 'ndims() is a non-ref scalar');

    my $x0d = PDL::ML::NDArray->from_pdl(float(5.0), backend => 'mock_aref');
    my @s0  = $x0d->shape;
    is_deeply(\@s0, [], '0-D scalar shape() is empty list');
    is($x0d->ndims, 0, '0-D scalar ndims() is 0');
};

subtest 'backend returning list from shape()' => sub {
    my $x2d = PDL::ML::NDArray->from_pdl(zeroes(float, 5, 6), backend => 'mock_list');
    is_deeply([ $x2d->shape ], [ 5, 6 ], 'shape() returns flat list');
    is($x2d->ndims, 2, 'ndims() returns 2');

    my $x0d = PDL::ML::NDArray->from_pdl(float(5.0), backend => 'mock_list');
    is_deeply([ $x0d->shape ], [], '0-D scalar shape() is empty list');
    is($x0d->ndims, 0, '0-D scalar ndims() is 0');
};

subtest 'subclass overriding shape() to return arrayref' => sub {
    my $sub = bless {}, 'MockNDArray::ArrayRefShapeSubclass';
    is($sub->ndims, 3, 'ndims() defensively handles subclass returning arrayref');
};

subtest 'cpu backend shape() and ndims() across ranks' => sub {
    my $s0 = PDL::ML::NDArray->from_pdl(float(1.0));
    is($s0->ndims, 0, 'cpu 0-D ndims == 0');
    is_deeply([ $s0->shape ], [], 'cpu 0-D shape is ()');

    my $s1 = PDL::ML::NDArray->from_pdl(zeroes(float, 4));
    is($s1->ndims, 1, 'cpu 1-D ndims == 1');
    is_deeply([ $s1->shape ], [ 4 ], 'cpu 1-D shape is (4)');

    my $s3 = PDL::ML::NDArray->from_pdl(zeroes(float, 2, 3, 4));
    is($s3->ndims, 3, 'cpu 3-D ndims == 3');
    is_deeply([ $s3->shape ], [ 2, 3, 4 ], 'cpu 3-D shape is (2, 3, 4)');
};

done_testing();
