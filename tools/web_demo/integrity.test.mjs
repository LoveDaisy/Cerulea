import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {sha256} from '../../web/demo/integrity.js';

test('plain HTTP SHA-256 fallback matches FIPS vectors and independent Node crypto',async()=>{
  const descriptor=Object.getOwnPropertyDescriptor(globalThis,'crypto');
  Object.defineProperty(globalThis,'crypto',{value:undefined,configurable:true});
  try{
    const vectors=[['','e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'],
      ['abc','ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad']];
    for(const [text,expected] of vectors)assert.equal(await sha256(new TextEncoder().encode(text).buffer),expected);
    for(const n of [0,1,3,55,56,64,65,1000,20000]){
      const bytes=Uint8Array.from({length:n},(_,i)=>i%256);
      assert.equal(await sha256(bytes.buffer),createHash('sha256').update(bytes).digest('hex'));
    }
  }finally{
    if(descriptor)Object.defineProperty(globalThis,'crypto',descriptor);else delete globalThis.crypto;
  }
});
