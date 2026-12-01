"""Failure-only reference observations; never infer unobserved candidate intermediates."""
import torch

def point(tensor,index):
 value=tensor.detach().contiguous().flatten()[index]
 return {'value':float(value.item()),'raw_bytes_hex':bytes(value.reshape(1).view(torch.uint8).cpu().tolist()).hex(),'dtype':str(tensor.dtype)}

def reference_stages(task,inputs,position):
 key=getattr(task,'key',None)
 if key not in ('matmul_v1','matmul_bias_silu_v1'):return None
 row,col=position;a,b=inputs[:2]
 # Use the same full FP32 backend call as the formal reference, not a reordered scalar dot.
 product=a.float()@b.float();c=product.half();s={'position':position,'P_fp32':float(product[row,col].item()),'C_fp16':float(c[row,col].item()),'P_bits':point(product,row*product.shape[1]+col),'C_bits':point(c,row*c.shape[1]+col),'candidate_intermediates':'unknown','reference_product':'full FP32 backend GEMM; formal reference, not exact dot'}
 if key=='matmul_bias_silu_v1':
  d=(c.float()+inputs[2].float()).half();y=torch.nn.functional.silu(d.float()).half()
  s.update(D_fp16=float(d[row,col].item()),Y_fp16=float(y[row,col].item()),D_bits=point(d,row*d.shape[1]+col),Y_bits=point(y,row*y.shape[1]+col))
 else:s['Y_fp16']=s['C_fp16']
 exact=(a[row].double().cpu()*b[:,col].double().cpu()).sum().item()
 s['independent_fp64_dot']=exact;s['independent_dot_note']='CPU FP64 selected coordinate; distinct accumulation order, not substituted reference'
 return s

def enrich(task,inputs,result):
 if result.get('first_violation'):
  try:
   stages=reference_stages(task,inputs,result['first_violation']['position'])
   if stages is not None:result['first_violation']['reference_stages']=stages
  except Exception as error:result['reference_diagnostic_error']=type(error).__name__+': '+str(error)[:300]
 return result
