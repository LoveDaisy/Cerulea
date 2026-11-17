// SHA-256 fallback for plain HTTP LAN device previews (SubtleCrypto requires HTTPS).
// Constants are the fractional cube roots of the first 64 primes, per FIPS 180-4.
export async function sha256(bytes) {
  if (globalThis.crypto?.subtle) {
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    return [...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('');
  }
  const K = new Uint32Array(64); let n=2, count=0;
  while(count<64) { let prime=true; for(let i=2;i*i<=n;i++)if(n%i===0){prime=false;break;}
    if(prime)K[count++]=(Math.cbrt(n)%1)*2**32; n++; }
  const src = new Uint8Array(bytes), size=Math.ceil((src.length+9)/64)*64;
  const pad=new Uint8Array(size); pad.set(src); pad[src.length]=128;
  const view=new DataView(pad.buffer); view.setUint32(size-8,Math.floor(src.length/2**29));view.setUint32(size-4,src.length*8);
  const H=new Uint32Array([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]);
  const w=new Uint32Array(64),rotr=(x,n)=>(x>>>n)|(x<<(32-n));
  for(let off=0;off<size;off+=64){
    for(let i=0;i<16;i++)w[i]=view.getUint32(off+4*i);
    for(let i=16;i<64;i++) {const a=w[i-15],b=w[i-2];w[i]=w[i-16]+(rotr(a,7)^rotr(a,18)^(a>>>3))+w[i-7]+(rotr(b,17)^rotr(b,19)^(b>>>10));}
    let [a,b,c,d,e,f,g,h]=H;
    for(let i=0;i<64;i++){const t1=(h+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+K[i]+w[i])>>>0;
      const t2=((rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c)))>>>0;
      h=g;g=f;f=e;e=(d+t1)>>>0;d=c;c=b;b=a;a=(t1+t2)>>>0;}
    [a,b,c,d,e,f,g,h].forEach((v,i)=>H[i]=(H[i]+v)>>>0);
  }
  return [...H].map(x=>x.toString(16).padStart(8,'0')).join('');
}
