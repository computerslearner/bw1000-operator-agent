"""Exact dyadic dot oracle for selected FP16 GEMM coordinates (diagnostic only)."""
import struct

def half_units(bits):
 sign=-1 if bits&0x8000 else 1
 exponent=(bits>>10)&31;fraction=bits&1023
 if exponent==31:raise ValueError('finite FP16 required')
 return sign*(fraction if exponent==0 else (1024+fraction)<<(exponent-1))

def _rne(value,shift):
 if shift<=0:return value<<(-shift)
 q,r=divmod(value,1<<shift);half=1<<(shift-1)
 return q+int(r>half or (r==half and q&1))

def round_bits(integer,scale,width):
 """Round integer*2^-scale exactly to binary16/binary32, ties to even."""
 if width not in (16,32):raise ValueError('unsupported IEEE width')
 p,eb,bias=(11,5,15) if width==16 else (24,8,127)
 sign=(1<<(width-1)) if integer<0 else 0;n=abs(integer)
 if not n:return sign
 emin=1-bias;emax=bias;e=n.bit_length()-1-scale
 if e<emin:
  q=_rne(n,scale+emin-(p-1))
  return sign|q
 q=_rne(n,n.bit_length()-p)
 if q==(1<<p):q>>=1;e+=1
 if e>emax:return sign|(((1<<eb)-1)<<(p-1))
 return sign|((e+bias)<<(p-1))|(q- (1<<(p-1)))

def exact_dot(a_bits,b_bits):
 if len(a_bits)!=len(b_bits):raise ValueError('dot length mismatch')
 total=sum(half_units(int(a))*half_units(int(b)) for a,b in zip(a_bits,b_bits))
 return {'exact_scaled_integer':str(total),'binary_scale':-48,
         'value_FP64_display':total*2**-48,
         'rounded_FP16_bits':round_bits(total,48,16),
         'rounded_FP32_bits':round_bits(total,48,32)}
