#!/usr/bin/env python3
import json, os, struct, sys, subprocess, shutil, re
from pathlib import Path

BASE = Path(sys.argv[1] if len(sys.argv)>1 else '/home/mo/ai/gufolab/models/nemochonk-base')
OUT = Path(sys.argv[2] if len(sys.argv)>2 else '/home/mo/ai/gufolab/models/nemochonk-mx4t')
# refuse if download incomplete (aria2 control files)
if any(BASE.glob('*.aria2')):
    print('base download incomplete: .aria2 controls present', file=sys.stderr)
    sys.exit(2)

def parse_header(path):
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        hdr=json.loads(f.read(n))
    return hdr, 8+n

idx=json.load(open(BASE/'consolidated.safetensors.index.json'))
w=idx['weight_map']
shards=sorted(set(w.values()))
headers={}
for s in shards:
    p=BASE/s
    hdr,payload=parse_header(p)
    headers[s]=(str(p),hdr,payload)

def tensor_info(name):
    s=w[name]
    fn,hdr,payload=headers[s]
    e=hdr[name]
    b,e2=e['data_offsets']
    return fn,payload+b,e2-b,e['shape'],e['dtype']

prefixes=[]
for k in w:
    m=re.match(r'(layers\.\d+|mtp_layers\.\d+)\.experts\.0\.w1\.weight$', k)
    if m: prefixes.append(m.group(1))
prefixes=sorted(set(prefixes), key=lambda p:(0 if p.startswith('layers.') else 1, int(p.rsplit('.', 1)[-1])))
print('moe prefixes', len(prefixes), prefixes[:3], prefixes[-2:])

OUT.mkdir(parents=True,exist_ok=True)
for s in shards:
    dst=OUT/s
    if dst.is_symlink() or dst.exists(): dst.unlink()
    os.symlink(os.path.abspath(BASE/s), dst)
shutil.copy2(BASE/'tekken.json', OUT/'tekken.json')
if (BASE/'LICENSE.md').exists(): shutil.copy2(BASE/'LICENSE.md', OUT/'LICENSE.md')
params=json.load(open(BASE/'params.json'))
params['gufo_expert_quant']='mx4i'
(OUT/'params.json').write_text(json.dumps(params,indent=2)+'\n')

E=512; FF=4096; LAT=768
up_bytes_e=FF*(LAT//32)*17
dn_bytes_e=LAT*(FF//32)*17
layout={}; tensors=[]; off=0
def add(name,nb):
    global off
    layout[name]=off; tensors.append((name,nb)); off+=nb
for p in prefixes:
    add(f'{p}.gufo_mx4i_up_weights', E*up_bytes_e)
    add(f'{p}.gufo_mx4i_down_weights', E*dn_bytes_e)
    pad=(-off)%256
    off+=pad
total=off
hdr={}
for name,nb in tensors:
    hdr[name]={'dtype':'U8','shape':[nb],'data_offsets':[layout[name],layout[name]+nb]}
header=json.dumps(hdr,separators=(',',':')).encode()
header += b' '*((-(8+len(header)))%8)
out_saf=OUT/'gufo_mx4i.safetensors'
with open(out_saf,'wb') as f:
    f.write(struct.pack('<Q',len(header))); f.write(header); f.truncate(8+len(header)+total)
print('overlay',out_saf,'header',len(header),'payload',total,'total',8+len(header)+total)
w2=dict(w)
for name,_ in tensors: w2[name]='gufo_mx4i.safetensors'
idx2={'metadata':idx.get('metadata',{}),'weight_map':w2}
(OUT/'consolidated.safetensors.index.json').write_text(json.dumps(idx2))

# manifest for C++ converter
payload_off=8+len(header)
import tempfile
workdir=Path(tempfile.mkdtemp(prefix='gufo-mx4t-'))
manifest=workdir/'manifest.txt'
with open(manifest,'w') as f:
    f.write(f'{len(prefixes)}\n')
    for p in prefixes:
        names=[f'{p}.gufo_mx4i_{k}' for k in ['up_weights','down_weights']]
        f.write(f'{p} '+' '.join(str(payload_off+layout[n]) for n in names)+'\n')
    for li,p in enumerate(prefixes):
        for e in range(E):
            rec=[]
            for suf in ['w1.weight','w1.weight_scale','w2.weight','w2.weight_scale']:
                name=f'{p}.experts.{e}.{suf}'
                fn,o,nb,shape,_=tensor_info(name)
                rec.append(f'{fn} {o} {nb}')
            f.write('EXPERT '+str(li)+' '+str(e)+' '+' '.join(rec)+'\n')
print('manifest written',manifest.stat().st_size)

cpp=r'''
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <unordered_map>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>
struct Mapped { uint8_t* data=nullptr; size_t size=0; };
static Mapped map_file(const std::string& p, bool write, size_t trunc_size=0){
  Mapped m; int fd=open(p.c_str(), write?O_RDWR:O_RDONLY);
  if(fd<0){perror(p.c_str()); exit(1);} 
  if(write && trunc_size){ if(ftruncate(fd,trunc_size)){perror("ftruncate"); exit(1);} }
  struct stat st; fstat(fd,&st); m.size=st.st_size;
  m.data=(uint8_t*)mmap(nullptr,m.size,write?(PROT_READ|PROT_WRITE):PROT_READ,MAP_SHARED,fd,0);
  if(m.data==MAP_FAILED){perror("mmap"); exit(1);} 
  return m;
}
struct LInfo{char name[128]; uint64_t uw,dw;};
struct Exp{int li,e; std::string files[4]; uint64_t offs[4];};
static inline void pack_blocks(const uint8_t* src_c, const uint8_t* src_s,
                               uint8_t* dst, uint32_t rows, uint32_t k){
  const uint32_t blocks=k/32;
  const uint32_t row_code_bytes=k/2;
  const uint32_t row_bytes=blocks*17;
  for(uint32_t r=0;r<rows;r++){
    const uint8_t* sc=src_c+(uint64_t)r*row_code_bytes;
    const uint8_t* ss=src_s+(uint64_t)r*blocks;
    uint8_t* d=dst+(uint64_t)r*row_bytes;
    for(uint32_t b=0;b<blocks;b++){
      const uint8_t* src=sc+(uint64_t)b*16;
      uint8_t* out=d+(uint64_t)b*17;
      out[0]=ss[b];
      for(int j=0;j<16;j++){
        const uint8_t a=src[j/2];
        const uint8_t c=src[j/2+8];
        const uint8_t lo=(j&1)?(a>>4):(a&15);
        const uint8_t hi=(j&1)?(c>>4):(c&15);
        out[1+j]=(uint8_t)(lo | (hi<<4));
      }
    }
  }
}
int main(int argc,char**argv){
  if(argc<5){fprintf(stderr,"usage: %s manifest overlay total_size payload_off\n",argv[0]); return 2;}
  FILE* mf=fopen(argv[1],"r"); if(!mf){perror("manifest");return 1;}
  int nlayers; if(fscanf(mf,"%d",&nlayers)!=1) return 1;
  std::vector<LInfo> ls(nlayers);
  for(int i=0;i<nlayers;i++){
    if(fscanf(mf,"%127s %lu %lu",ls[i].name,&ls[i].uw,&ls[i].dw)!=3) return 1;
  }
  struct ExpT{int li,e; std::string files[4]; uint64_t offs[4];};
  std::vector<ExpT> exps; exps.reserve(nlayers*512);
  char line[4096]; fgets(line,sizeof(line),mf);
  while(fgets(line,sizeof(line),mf)){
    if(strncmp(line,"EXPERT ",7)!=0) continue;
    ExpT x; char* p=line+7; char* end;
    x.li=strtol(p,&end,10); p=end; x.e=strtol(p,&end,10); p=end;
    for(int t=0;t<4;t++){
      char fn[1024]; while(*p==' ')p++; sscanf(p,"%1023s",fn); p+=strlen(fn);
      x.files[t]=fn; x.offs[t]=strtoull(p,&end,10); p=end; (void)strtoull(p,&end,10); p=end;
    }
    exps.push_back(std::move(x));
  }
  fclose(mf);
  std::unordered_map<std::string,Mapped> maps;
  for(auto& x:exps) for(int t=0;t<4;t++) if(!maps.count(x.files[t])) maps[x.files[t]]=map_file(x.files[t],false);
  uint64_t total_size=strtoull(argv[3],nullptr,10);
  Mapped out=map_file(argv[2],true,total_size);
  const uint32_t UP_ROWS=4096,UP_K=768,DN_ROWS=768,DN_K=4096;
  const uint64_t ue=(uint64_t)UP_ROWS*(UP_K/32)*17;
  const uint64_t de=(uint64_t)DN_ROWS*(DN_K/32)*17;
  fprintf(stderr,"pack %zu experts on %d threads, total %lu bytes\n",exps.size(),omp_get_max_threads(),total_size);
  #pragma omp parallel for schedule(dynamic,4)
  for(size_t ii=0; ii<exps.size(); ii++){
    const auto& x=exps[ii]; const auto& L=ls[x.li];
    const uint8_t* w1=(const uint8_t*)maps[x.files[0]].data+x.offs[0];
    const uint8_t* s1=(const uint8_t*)maps[x.files[1]].data+x.offs[1];
    const uint8_t* w2=(const uint8_t*)maps[x.files[2]].data+x.offs[2];
    const uint8_t* s2=(const uint8_t*)maps[x.files[3]].data+x.offs[3];
    pack_blocks(w1,s1,out.data+L.uw+(uint64_t)x.e*ue,UP_ROWS,UP_K);
    pack_blocks(w2,s2,out.data+L.dw+(uint64_t)x.e*de,DN_ROWS,DN_K);
  }
  msync(out.data,out.size,MS_SYNC);
  fprintf(stderr,"done\n");
  return 0;
}
'''
cpp_path=workdir/'convert_mx4t.cpp'; cpp_path.write_text(cpp)
exe=workdir/'convert_mx4t'
subprocess.check_call(['g++','-O3','-march=native','-fopenmp','-std=c++17',str(cpp_path),'-o',str(exe)])
print('compiled converter; running conversion...', flush=True)
subprocess.check_call([str(exe), str(manifest), str(out_saf), str(8 + len(header) + total), str(payload_off)])
print('converted', OUT)
