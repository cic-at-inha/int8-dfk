#include <cstdint>
extern "C" int int8dfk_exp_g2_warp4(uint64_t stream,const int8_t* codes,const double* base,double* output,int nao,int naop,int kp,int split_k,int triangle,int tile_map,const uint8_t* mask,const uint8_t* output_mask,int zero_output);
extern "C" int int8dfk_exp_g2_warp8(uint64_t stream,const int8_t* codes,const double* base,double* output,int nao,int naop,int kp,int split_k,int triangle,int tile_map,const uint8_t* mask,const uint8_t* output_mask,int zero_output);
extern "C" __attribute__((visibility("default"))) int int8dfk_sm100_g2_fused64(uint64_t stream,const int8_t* codes,const double* base,double* output,int nao,int naop,int kp,int split_k,int triangle,int tile_map,const uint8_t* mask,const uint8_t* output_mask,int zero_output) {
  return nao>=0?int8dfk_exp_g2_warp8(stream,codes,base,output,nao,naop,kp,split_k,triangle,tile_map,mask,output_mask,zero_output):int8dfk_exp_g2_warp4(stream,codes,base,output,nao,naop,kp,split_k,triangle,tile_map,mask,output_mask,zero_output);
}
