"""Word edit alignment with free spacing and explicitly approved phrase pairs."""
from benchmark_asr import normalize

PREVIOUS = (("நித்திரை கொள்ளக்கூடியாயிருந்தது", "நித்திரோள்ளக் கூடியாய் இருந்தது"),)
DIALECT = (
    ("எண்டு", "என்று"),
    ("பாக்கின்றோம்", "பார்க்கின்றோம்"),
    ("பாக்குறோம்", "பார்க்கிறோம்"),
    ("பாருங்க", "பாருங்கள்"),
    ("பாப்போம்", "பார்ப்போம்"),
    ("நாங்க", "நாங்கள்"),
    ("இண்டைக்கு", "இன்றைக்கு"),
    ("எண்டால்", "என்றால்"),
    ("பாத்தோம்", "பார்த்தோம்"),
)
PAIRS = PREVIOUS + DIALECT

def spans(tokens, phrase):
    key = normalize(phrase).replace(" ", "")
    for i, word in enumerate(tokens):
        if not key.startswith(word):
            continue
        x = ""
        for j in range(i, len(tokens)):
            x += tokens[j]
            if x == key:
                yield i, j + 1
                break
            if not key.startswith(x):
                break

def alignment(a, b, pairs=PAIRS):
    """Return (kind, ref_start, ref_end, hyp_start, hyp_end) for one optimal path."""
    special = {}
    for u,v in pairs:
        for x,y in ((u,v),(v,u)):
            for i,k in spans(a,x):
                for j,l in spans(b,y):
                    special.setdefault((i,j),[]).append((k,l,'dialect' if (u,v) in DIALECT else 'phrase'))
    n,m = len(a),len(b)
    cost = [[n+m+1]*(m+1) for _ in range(n+1)]
    path = [[None]*(m+1) for _ in range(n+1)]
    cost[n][m]=0
    for i in range(n,-1,-1):
        for j in range(m,-1,-1):
            if i==n and j==m:continue
            choices=[]
            for k,l,kind in special.get((i,j),()):
                choices.append((cost[k][l],kind,k,l))
            if i<n and j<m:
                if a[i]==b[j]:
                    choices.append((cost[i+1][j+1],'equal',i+1,j+1))
                elif a[i].startswith(b[j]) or b[j].startswith(a[i]):
                    x,y=a[i],b[j]
                    k,l=i+1,j+1
                    while x!=y:
                        if x.startswith(y) and l<m:
                            y+=b[l];l+=1
                        elif y.startswith(x) and k<n:
                            x+=a[k];k+=1
                        else:break
                    if x==y:choices.append((cost[k][l],'space',k,l))
                choices.append((1+cost[i+1][j+1],'replace',i+1,j+1))
            if i<n:choices.append((1+cost[i+1][j],'delete',i+1,j))
            if j<m:choices.append((1+cost[i][j+1],'insert',i,j+1))
            c,tag,k,l=min(choices,key=lambda p:p[0])
            cost[i][j]=c
            path[i][j]=(tag,i,k,j,l)
    i=j=0
    while i<n or j<m:
        step=path[i][j]
        yield step
        i,j=step[2],step[4]

def evaluate(reference, hypothesis, pairs=PAIRS):
    a,b=normalize(reference).split(),normalize(hypothesis).split()
    result=dict(s=0,d=0,i=0,n=len(a),refFlags=[],mixedFlags=[],accepted=[])
    for tag,i,k,j,l in alignment(a,b,pairs):
        if tag in ('space','phrase','dialect'):
            result['accepted'].append((tag,' '.join(a[i:k]),' '.join(b[j:l])))
        elif tag!='equal':
            result[dict(replace='s',delete='d',insert='i')[tag]]+=1
            result['refFlags'].extend(range(i,k))
            result['mixedFlags'].extend(range(j,l))
    result['e']=sum(result[t] for t in 'sdi')
    return result
