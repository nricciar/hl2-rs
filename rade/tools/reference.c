/* Makes the test data in ../tests/data and the weight blobs in ../assets from
   the C reference, freedv/rade_c. Not part of any build: see ../README.md.

     tx <speech16k.wav> <out.i16>        transmit with callsign K1ABC
     rx <in.i16> <prefix> [int8]         receive: <prefix>.sym, <prefix>.feat
     nets <out> [int8]                   decoder and frame sync on random input
     fargan <in.feat> <out.pcm>          vocoder
     blob <out> [float] / fblob <out>    RADE / FARGAN weights

   `int8` drops the float weights rade_c otherwise prefers. SIMD=1 selects
   Opus's SIMD kernels at run time. */
#include "config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rade_tx_v2.h"
#include "rade_rx_v2.h"
#include "rade_speech.h"
#include "fargan.h"
#include "cpu_support.h"
#define ARCH (getenv("SIMD")?opus_select_arch():0)
static const char *K1ABC="1101100000101110110010010001100100011010111001110111111010010010011111101001110110110000100111001000101000010011";
static void nofloat(RADEDecV2*m){LinearLayer*l=(LinearLayer*)m;int n=sizeof(*m)/sizeof(*l);for(int i=0;i<n;i++)if(l[i].weights)l[i].float_weights=NULL;}
static void *slurp(const char*f,long*n){FILE*h=fopen(f,"rb");if(!h){perror(f);exit(1);}fseek(h,0,2);*n=ftell(h);rewind(h);void*b=malloc(*n+16);if(fread(b,1,*n,h)!=*n)exit(1);fclose(h);return b;}
static FILE*out(const char*p,const char*s){char b[512];snprintf(b,512,"%s%s",p,s);return fopen(b,"wb");}
static rade_tx_v2_state tx; static rade_rx_v2_state rx;
static void wr(FILE*f,RADE_COMP*c,int n){for(int i=0;i<n;i++){short s=(short)lrintf(fmaxf(-32767,fminf(32767,c[i].real*16384.f)));fwrite(&s,2,1,f);}}
int main(int c,char**v){
  int i8=c>1&&!strcmp(v[c-1],"int8");
  if(!strcmp(v[1],"tx")){ long n;char*w=slurp(v[2],&n);short*p=(short*)(w+44);n=(n-44)/2;FILE*f=fopen(v[3],"wb");
    rade_tx_v2_init(&tx,1);rade_speech_enc*e=rade_speech_enc_open();RADE_COMP o[960];float ft[144];short z[2400]={0};fwrite(z,2,2400,f);
    FILE*g=out(v[3],".feat");int s=0;
    for(long i=0;i+640<=n;i+=640){for(int k=0;k<4;k++)rade_speech_enc_frame(e,p+i+160*k,ft+36*k);fwrite(ft,4,144,g);
      rade_tx_v2_set_data_symbol(&tx,K1ABC[s++%112]=='1'?-1.f:1.f);wr(f,o,rade_tx_v2_process(&tx,o,ft));}
    wr(f,o,rade_tx_v2_eoo(&tx,o));fwrite(z,2,2400,f);fwrite(z,2,2400,f);fclose(f);fclose(g);
  } else if(!strcmp(v[1],"rx")){ long n;short*p=slurp(v[2],&n);n/=2;rade_rx_v2_init(&rx,1);rx.arch=ARCH;
    fprintf(stderr,"float path in use: %d\n",rx.dec_model.dec_v2_glu1.float_weights!=NULL); if(i8)nofloat(&rx.dec_model);
    FILE*a=out(v[3],".sym"),*b=out(v[3],".feat");long i=0;RADE_COMP in[200];float ft[144];
    while(i+rx.nin<=n){int nin=rx.nin;for(int k=0;k<nin;k++){in[k].real=p[i+k]*(2.f/16384.f);in[k].imag=0;}i+=nin;
      int r=rade_rx_v2_process(&rx,ft,in);float q[8]={rx.state,nin,r,rx.delta_hat,rx.freq_offset,rx.snr_est_dB,(r&1)?rx.data_symbol:0,rx.mistune};fwrite(q,4,8,a);
      if(r&1)for(int k=0;k<4;k++)fwrite(ft+36*k,4,20,b);}
    fprintf(stderr,"n_acq %d frames %d veto %d\n",rx.n_acq,rx.i,rx.n_veto);
  } else if(!strcmp(v[1],"nets")){ rade_rx_v2_init(&rx,1);rx.arch=ARCH;if(i8)nofloat(&rx.dec_model);FILE*f=out(v[2],"");srand(1);
    for(int i=0;i<24;i++){float z[56],o[84],s;for(int k=0;k<56;k++)z[k]=2.f*rand()/RAND_MAX-1.f;rade_core_decoder_v2(&rx.dec_state,&rx.dec_model,o,z,rx.arch);s=rade_frame_sync(&rx.sync_model,z,rx.arch);fwrite(z,4,56,f);fwrite(o,4,84,f);fwrite(&s,4,1,f);}
  } else if(!strcmp(v[1],"fargan")){ long n;float*x=slurp(v[2],&n);n/=80;FILE*f=fopen(v[3],"wb");static FARGANState d;float z0[320]={0},z1[180]={0};fargan_init(&d);d.arch=ARCH;fargan_cont(&d,z0,z1);
    for(long i=0;i<n;i++){float ft[36]={0},pcm[160];memcpy(ft,x+20*i,80);fargan_synthesize(&d,pcm,ft);fwrite(pcm,4,160,f);}
  } else if(!strcmp(v[1],"blob")){ /* DNNw blob: int8 layers without their float copies unless 'float' */
    int keep=c>3&&!strcmp(v[3],"float");FILE*f=fopen(v[2],"wb");const WeightArray*L[2]={radedecv2_arrays,radesync_arrays};
    for(int j=0;j<2;j++)for(const WeightArray*a=L[j];a->name;a++){int L2=strlen(a->name);char t[128];strcpy(t,a->name);
      if(!keep&&(strstr(t,"_subias")||strstr(t,"_weights_idx")))continue; /* unused; every index is fully dense */
      if(!keep&&L2>6&&!strcmp(t+L2-6,"_float")){strcpy(t+L2-6,"_int8");int has=0;for(const WeightArray*q=L[j];q->name;q++)has|=!strcmp(q->name,t);if(has)continue;}
      unsigned char h[64]={0};int ver=0,bs=(a->size+63)/64*64;memcpy(h,"DNNw",4);memcpy(h+4,&ver,4);memcpy(h+8,&a->type,4);memcpy(h+12,&a->size,4);memcpy(h+16,&bs,4);strncpy((char*)h+20,a->name,43);
      fwrite(h,1,64,f);fwrite(a->data,1,a->size,f);unsigned char z[64]={0};fwrite(z,1,bs-a->size,f);}
  }
  else if(!strcmp(v[1],"fblob")){extern const WeightArray fargan_arrays[];FILE*f=fopen(v[2],"wb");for(const WeightArray*a=fargan_arrays;a->name;a++){
      unsigned char h[64]={0};int bs=(a->size+63)/64*64;memcpy(h,"DNNw",4);memcpy(h+8,&a->type,4);memcpy(h+12,&a->size,4);memcpy(h+16,&bs,4);strncpy((char*)h+20,a->name,43);
      fwrite(h,1,64,f);fwrite(a->data,1,a->size,f);unsigned char z[64]={0};fwrite(z,1,bs-a->size,f);}}
  return 0;}
