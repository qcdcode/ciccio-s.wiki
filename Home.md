```
ALWAYS_INLINE void unrolledSumProd(SimdSu3Field<Fund>& simdField1,const SimdSu3Field<Fund>& simdField2,const SimdSu3Field<Fund>& simdField3)
{
  ASM_BOOKMARK_BEGIN("UnrolledSIMD");
  
  //#pragma omp parallel for
  for(int iFusedSite=0;iFusedSite<simdField1.fusedVol;iFusedSite++)
    {
      auto a=simdField1.simdSite(iFusedSite); // This copy gets compiled away, and no alias is induced
      const auto &b=simdField2.simdSite(iFusedSite);
      const auto &c=simdField3.simdSite(iFusedSite);
      
      unrollFor<NCOL>([&](const int& i){
			 unrollFor<NCOL>([&](const int& k){
					    unrollFor<NCOL>([&](const int& j)
							    {
							      a[i][j].sumProd(b[i][k],c[k][j]);
							     });});});
      simdField1.simdSite(iFusedSite)=a;
    }
  
  ASM_BOOKMARK_END("UnrolledSIMD");
}
```

```   
 /// Product with another complex
    ALWAYS_INLINE Complex& sumProd(const Complex oth1,const Complex oth2) //Don't take it by reference or aliasing might arise
    {
      /// Alias for this
      Complex& t=*this;
      
      // Dumb compiler would not fuse this if we put together
      t[RE]+=oth1[RE]*oth2[RE];
      t[RE]-=oth1[IM]*oth2[IM];
      t[IM]+=oth1[RE]*oth2[IM];
      t[IM]+=oth1[IM]*oth2[RE];
      
      return t;
    }
  };
```

Gets compiled to 4*NCOL*NCOL*NCOL SIMD operations + loads/writes

```        vmovapd (%rcx), %ymm15
        vmovapd (%rdx), %ymm14
        vmovapd %ymm15, %ymm10
        **vfmadd213pd**     (%rax), %ymm14, %ymm10
        vmovapd 32(%rcx), %ymm11
        vmovapd 32(%rdx), %ymm7
        vmovapd 64(%rdx), %ymm13
        vmovapd 96(%rdx), %ymm6
        vmovapd 128(%rdx), %ymm12
        **vfnmadd231pd**    %ymm7, %ymm11, %ymm10
        vmovapd 160(%rdx), %ymm5
        vmovapd %ymm15, %ymm3
        vmovapd %ymm13, %ymm9
        vmovapd %ymm6, %ymm8
        vmovapd %ymm12, %ymm0
        vmovapd 64(%rcx), %ymm4
        **vfmadd213pd**     _32(%rax)_, %ymm7, %ymm3
        vfmadd213pd     64(%rax), %ymm15, %ymm9
        vfmadd213pd     96(%rax), %ymm15, %ymm8
        vfmadd213pd     128(%rax), %ymm15, %ymm0
        vfmadd213pd     160(%rax), %ymm5, %ymm15
        vfmadd231pd     192(%rdx), %ymm4, %ymm10
        vmovapd 96(%rcx), %ymm2
        vfmadd231pd     %ymm14, %ymm11, %ymm3
        vfnmadd231pd    %ymm11, %ymm6, %ymm9
        vfmadd231pd     %ymm11, %ymm13, %ymm8
        vfnmadd231pd    %ymm11, %ymm5, %ymm0
        vfmadd132pd     %ymm12, %ymm15, %ymm11
        vfnmadd231pd    224(%rdx), %ymm2, %ymm10
        vmovapd 128(%rcx), %ymm1
        vfmadd231pd     224(%rdx), %ymm4, %ymm3
        vfmadd231pd     256(%rdx), %ymm4, %ymm9
        vfmadd231pd     288(%rdx), %ymm4, %ymm8
        vfmadd231pd     320(%rdx), %ymm4, %ymm0
        vfmadd132pd     352(%rdx), %ymm11, %ymm4
...
```

On my laptop

![On my laptop](https://github.com/sunpho84/ciccio-s/blob/develop/fxy.png)



