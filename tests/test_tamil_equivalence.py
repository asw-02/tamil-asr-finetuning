from finetuning.tamil_equivalence import evaluate, DIALECT, PREVIOUS

def test_dialect():
    assert len(set(DIALECT))==9
    for x,y in DIALECT:
        for a,b in [(x,y),(y,x)]:
            assert evaluate(a,b,PREVIOUS)['e']==1
            assert evaluate(a,b)['e']==0
            assert evaluate(a+' எங்கள்மீது',b+' எங்கள் மீது')['e']==0
            assert evaluate(a+' பவுல்',b)['e']==1

def test_free_spacing_and_exception():
    for x,y in [('எங்கள்மீது','எங்கள் மீது'),('பெரும் பயிற்றையும்','பெரும்பயிற்றையும்'),('நித்திரை கொள்ளக்கூடியாயிருந்தது','நித்திரோள்ளக் கூடியாய் இருந்தது')]:
        for a,b in [(x,y),(y,x)]:
            r=evaluate('இது '+a+' தான்.', 'இது '+b+' தான்')
            assert r['e']==0 and not r['refFlags'] and not r['mixedFlags']
            assert r['n']==len(a.split())+2
            assert evaluate(a+' பவுல்',b)['e']==1

def test_no_fuzzy_match():
    assert evaluate('வறுத்த','வருத்த')['e']==1
    assert evaluate('எண்டுமே','என்றுமே')['e']==1
    assert evaluate('நித்திரை கொள்ள முடியுமா','நித்திரகொள்ள முடியும் அப்படி')['e']>0
    assert evaluate('அது','')['e']==1
    assert evaluate('','அது')['e']==1
