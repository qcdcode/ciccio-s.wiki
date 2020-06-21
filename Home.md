A generic routine to compute `a+=b*c` where `a,b,c` are fields of SU3 matrix

```
template <typename F1,
	  typename F2,
	  typename F3>
INLINE_FUNCTION void su3FieldsSumProd(SU3Field<F1>& _field1,const SU3Field<F2>& _field2,const SU3Field<F3>& _field3)
{
  // Cast to the actual type
  F1& field1=_field1;
  const F2& field2=_field2;
  const F3& field3=_field3;
  
  field1.sitesLoop(KERNEL_LAMBDA_BODY(const int iSite)
		   {
		     // This puts a bookmark in the assembly to check
		     // the compiler implementation
		     BOOKMARK_BEGIN_sumProd((F2*){});
		     
		     /// Take access to the looping site, so the
		     /// compiler needs not to recompute the full
		     /// index for each color components, and it has a
		     /// clearer view which makes it easier to produce
		     /// optimized code
		     auto f1=field1.site(iSite);
		     auto f2=field2.site(iSite);
		     auto f3=field3.site(iSite);
		     
		     // This could be moved to a dedicated routine but it he
		     
		     UNROLLED_FOR(i,NCOL)
		       UNROLLED_FOR(k,NCOL)
		         UNROLLED_FOR(j,NCOL)
		           {
			     // Unroll the complex product, since with
			     // gpu we have torn apart real and
			     // imaginay part
			     
			     /// Result real and imaginary part
			     auto& f1r=f1(i,j,RE);
			     auto& f1i=f1(i,j,IM);
			     
			     /// First opeand, real and imaginary
			     const auto f2r=f2(i,k,RE);
			     const auto f2i=f2(i,k,IM);
			     
			     /// Second operand, real and imaginary
			     const auto f3r=f3(k,j,RE);
			     const auto f3i=f3(k,j,IM);
			     
			     // Adds the real part
			     f1r+=f2r*f3r;
			     f1r-=f2i*f3i;
			     
			     // Adds the imaginary part of the product
			     f1i+=f2r*f3i;
			     f1i+=f2i*f3r;
			   }
		         UNROLLED_FOR_END;
		       UNROLLED_FOR_END;
		     UNROLLED_FOR_END;
		     
		     // End of the bokkmarked assembly section
		     BOOKMARK_END_sumProd((F2*){});
		   }
    );
}
```
This can be called with a generic implementation of the SU3 field, namely 
`CpuSU3Field`, `SimdSU3Field` or `GpuSU3Field`. If the data is allocated on GPU, a cuda kernel is issued, otherwise the work is assigned to the thread pool. 

The name of the field type represents the chosen layout:

* `CpuSU3Field` a vector with spacetime, color(row), color(column) and real-imaginary components
* `GpuSU3Field` a vector with color(row), color(column), real-imaginary and spacetime components
* `SimdSU3Field` a vector with fused-spacetime, color(row), color(column), real-imaginary and spacetime components, the innermost are incorporated in the intrinsic datatype

Comparison with kokkos

![Comparison with kokkos](https://github.com/qcdcode/ciccio-s/blob/develop/kokkos-ciccios-abc.pdf)

Scaling with nthreads, Marconi A3

![Scaling on Marconi A3](https://github.com/qcdcode/ciccio-s/blob/develop/marconiA3scalingFraction.pdf)

Scaling on GPU with volume

![Scaling on GPU with volume](https://github.com/qcdcode/ciccio-s/blob/develop/mgpuPerformances.pdf)
