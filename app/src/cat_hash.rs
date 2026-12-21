// CityHash64 v1, adapted from the implementation used by CatBoost.
// Copyright (c) 2011 Google, Inc.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
// Source: https://github.com/catboost/catboost/blob/master/util/digest/city.cpp
use std::num::Wrapping;

type Word = Wrapping<u64>;
const K0: Word = Wrapping(0xc3a5c85c97cb3127);
const K1: Word = Wrapping(0xb492b66fbe98f273);
const K2: Word = Wrapping(0x9ae16a3b2f90404f);
const K3: Word = Wrapping(0xc949d7c7509e6557);

fn read64(s: &[u8], offset: usize) -> Word {
    let mut bytes = [0; 8];
    bytes.copy_from_slice(&s[offset..offset + 8]);
    Wrapping(u64::from_le_bytes(bytes))
}

fn read32(s: &[u8], offset: usize) -> Word {
    let mut bytes = [0; 4];
    bytes.copy_from_slice(&s[offset..offset + 4]);
    Wrapping(u32::from_le_bytes(bytes) as u64)
}

fn rot(v: Word, bits: u32) -> Word { Wrapping(v.0.rotate_right(bits)) }
fn mix(v: Word) -> Word { v ^ (v >> 47) }

fn hash16(u: Word, v: Word) -> Word {
    let mul = Wrapping(0x9ddfea08eb382d69);
    let a = mix((u ^ v) * mul);
    mix((v ^ a) * mul) * mul
}

fn hash_short(s: &[u8]) -> Word {
    let n = s.len();
    let len = Wrapping(n as u64);
    if n > 8 {
        let a = read64(s, 0);
        let b = read64(s, n - 8);
        return hash16(a, rot(b + len, n as u32)) ^ b;
    }
    if n >= 4 {
        let a = read32(s, 0);
        return hash16(len + (a << 3), read32(s, n - 4));
    }
    if n > 0 {
        let y = Wrapping(s[0] as u64 + ((s[n >> 1] as u64) << 8));
        let z = len + Wrapping((s[n - 1] as u64) << 2);
        return mix(y * K2 ^ z * K3) * K2;
    }
    K2
}

fn hash_medium(s: &[u8]) -> Word {
    let n = s.len();
    let a = read64(s, 0) * K1;
    let b = read64(s, 8);
    let c = read64(s, n - 8) * K2;
    let d = read64(s, n - 16) * K0;
    hash16(rot(a - b, 43) + rot(c, 30) + d,
           a + rot(b ^ K3, 20) - c + Wrapping(n as u64))
}

fn weak(s: &[u8], offset: usize, mut a: Word, mut b: Word) -> (Word, Word) {
    let w = read64(s, offset);
    let x = read64(s, offset + 8);
    let y = read64(s, offset + 16);
    let z = read64(s, offset + 24);
    a += w;
    b = rot(b + a + z, 21);
    let c = a;
    a += x + y;
    b += rot(a, 44);
    (a + z, b + c)
}

fn hash_33_64(s: &[u8]) -> Word {
    let n = s.len();
    let mut z = read64(s, 24);
    let mut a = read64(s, 0) + (Wrapping(n as u64) + read64(s, n - 16)) * K0;
    let mut b = rot(a + z, 52);
    let mut c = rot(a, 37);
    a += read64(s, 8);
    c += rot(a, 7);
    a += read64(s, 16);
    let vf = a + z;
    let vs = b + rot(a, 31) + c;
    a = read64(s, 16) + read64(s, n - 32);
    z = read64(s, n - 8);
    b = rot(a + z, 52);
    c = rot(a, 37);
    a += read64(s, n - 24);
    c += rot(a, 7);
    a += read64(s, n - 16);
    let wf = a + z;
    let ws = b + rot(a, 31) + c;
    let r = mix((vf + ws) * K2 + (wf + vs) * K0);
    mix(r * K0 + vs) * K2
}

pub fn city_hash(s: &[u8]) -> u64 {
    let n = s.len();
    if n <= 16 { return hash_short(s).0; }
    if n <= 32 { return hash_medium(s).0; }
    if n <= 64 { return hash_33_64(s).0; }
    let mut x = read64(s, 0);
    let mut y = read64(s, n - 16) ^ K1;
    let mut z = read64(s, n - 56) ^ K0;
    let mut v = weak(s, n - 64, Wrapping(n as u64), y);
    let mut w = weak(s, n - 32, Wrapping(n as u64) * K1, K0);
    z += mix(v.1) * K1;
    x = rot(z + x, 39) * K1;
    y = rot(y, 33) * K1;
    let end = (n - 1) & !63;
    for offset in (0..end).step_by(64) {
        x = rot(x + y + v.0 + read64(s, offset + 16), 37) * K1;
        y = rot(y + v.1 + read64(s, offset + 48), 42) * K1;
        x ^= w.1;
        y ^= v.0;
        z = rot(z ^ w.0, 33);
        v = weak(s, offset, v.1 * K1, x + w.0);
        w = weak(s, offset + 32, z + w.1, y);
        std::mem::swap(&mut z, &mut x);
    }
    hash16(hash16(v.0, w.0) + mix(y) * K1 + z,
           hash16(v.1, w.1) + x).0
}

pub fn cat_hash(s: &str) -> i32 { city_hash(s.as_bytes()) as u32 as i32 }

pub fn projection_hash(current: u64, value: u64) -> u64 {
    const MAGIC: u64 = 0x4906ba494954cb65;
    MAGIC.wrapping_mul(current.wrapping_add(MAGIC.wrapping_mul(value)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_catboost_hashes() {
        assert_eq!(cat_hash("A"), 1343633897);
        assert_eq!(cat_hash("B"), -254607792);
        assert_eq!(cat_hash("C"), -1100768289);
        assert_eq!(cat_hash("D"), -204260682);
    }
}
