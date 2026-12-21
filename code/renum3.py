import re,sys
p='/tmp/ms3/manuscript.md'; t=open(p).read()
t=t.replace('[0,1]','@@01@@').replace('[0, 1]','@@0_1@@')
body,refs=t.split('# References',1); refpart,appendix=refs.split('\n# Appendix A',1)
pat=re.compile(r'\[([\d,\-– ]+)\]')
def expand(s):
    out=[]
    for part in s.split(','):
        part=part.strip()
        if re.fullmatch(r'\d+[-–]\d+',part):
            a,b=map(int,re.split('[-–]',part)); out+=list(range(a,b+1))
        elif part.isdigit(): out.append(int(part))
    return out
order=[]
for m in pat.finditer(body):
    for n in expand(m.group(1)):
        if n not in order: order.append(n)
mp={o:i+1 for i,o in enumerate(order)}
def compress(nums):
    nums=sorted(set(nums)); out=[]; i=0
    while i<len(nums):
        j=i
        while j+1<len(nums) and nums[j+1]==nums[j]+1: j+=1
        out.append(f"{nums[i]}-{nums[j]}" if j-i>=2 else ",".join(str(x) for x in nums[i:j+1])); i=j+1
    return ",".join(out)
body=pat.sub(lambda m:'['+compress([mp[n] for n in expand(m.group(1))])+']',body)
d={int(a):b for a,b in re.findall(r'^\[(\d+)\] (.*)$',refpart,re.M)}
assert set(d)==set(order), (set(d)-set(order), set(order)-set(d))
t=body+'# References\n'+'\n'.join(f'[{mp[o]}] {d[o]}' for o in order)+'\n\n# Appendix A'+appendix
t=t.replace('@@01@@','[0,1]').replace('@@0_1@@','[0, 1]')
open(p,'w').write(t); print(len(order),'refs')
