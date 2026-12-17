from finetuning.v6_standard import standard,forms
from finetuning.v6_audio import stats
import numpy as np

def test_directional():
    raw='நாங்க இண்டைக்கு பாப்போம். அவர் என்ன சொல்லுறார் எண்டு பாருங்க!'
    punct,text,edits,flags=standard(raw)
    assert punct=='நாங்கள் இன்றைக்கு பார்ப்போம். அவர் என்ன சொல்கிறார் என்று பாருங்கள்!'
    assert text==punct.replace('.','').replace('!','')
    assert len(edits)==6 and flags==[]
    for dialect,written in forms.items():
        assert standard(dialect)[0]==written
        assert standard(written)[0]==written

def test_context():
    assert standard('கோபமும் மூண்டு',True)[0]=='கோபமும் மூண்டு'
    assert standard('மூண்டு பேரை')[0]=='மூன்று பேரை'
    assert standard('எங்க')[3]==['எங்க']
    assert standard('பாக்கியம் பாத்திரம் நித்திரோள்ளக் கூடியாய் இருந்தது')[2]==[]
    assert standard('நம்பிக்கையில அவர்களிடத்துல அறிந்திருக்குறோம்')[0]=='நம்பிக்கையில் அவர்களிடத்தில் அறிந்திருக்கிறோம்'

def test_rails():
    x=np.array([-32768]*3+[0,32767,-32768]+[32767]*4,dtype='<i2')
    assert stats(x)['rail']==9 and stats(x)['flat']==3
    assert stats(x)['peak']==32768
    assert stats(np.zeros(30,dtype='<i2'))['flat']==0
