"""Read a single Bruker experiment from a ZIP without unsafe extraction."""
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import numpy as np


def read_zip(upload, correct=True):
    import nmrglue as ng
    with zipfile.ZipFile(upload) as z, TemporaryDirectory() as tmp:
        files=z.infolist()
        if len(files)>10000 or sum(i.file_size for i in files)>200_000_000:
            raise ValueError('ZIP exceeds extraction limits.')
        for i in files:
            p=PurePosixPath(i.filename.replace('\\','/'))
            if p.is_absolute() or '..' in p.parts or any(':' in part for part in p.parts):
                raise ValueError('Unsafe ZIP path.')
        candidates=[i for i in files if PurePosixPath(i.filename).name=='fid']
        if len(candidates)!=1:
            raise ValueError('ZIP must contain exactly one Bruker 1D experiment with fid.')
        root=PurePosixPath(candidates[0].filename).parent
        for name in ('fid','acqus','acqu'):
            member=str(root/name)
            if member in z.namelist():
                (Path(tmp)/name).write_bytes(z.read(member))
        if not (Path(tmp)/'acqus').exists():
            raise ValueError('Missing acqus acquisition parameters.')
        dic,fid=ng.bruker.read(tmp,read_pulseprogram=False,read_procs=False)
        if fid.ndim!=1 or not np.iscomplexobj(fid):
            raise ValueError('Only complex 1D data are supported.')
        a=dic['acqus']; td=int(a['TD'])//2
        fid=fid[:td]
        if correct:
            fid=ng.bruker.remove_digital_filter(dic,fid)
        sw=float(a['SW_h']); obs=float(a['SFO1']); carrier=float(a['O1'])/obs
        return fid,sw,obs,carrier,str(a.get("NUC1", "unknown")).strip("<>")


def read_uploads(uploads, correct=True):
    """Read browser-selected files, preserving experiment-relative paths."""
    import io, hashlib
    entries={}
    for f in uploads:
        path=PurePosixPath(f.name.replace(chr(92),'/'))
        if path.name not in ('fid','acqus','acqu'): continue
        if path.is_absolute() or '..' in path.parts or any(':' in part for part in path.parts):
            raise ValueError('Unsafe file path.')
        if str(path) in entries: raise ValueError('Duplicate file name. Select one experiment folder.')
        entries[str(path)]=f.getvalue()
    if sum(map(len,entries.values()))>200_000_000: raise ValueError('Data exceeds size limit.')
    buf=io.BytesIO()
    digest=hashlib.sha256()
    with zipfile.ZipFile(buf,'w') as z:
        for name,data in sorted(entries.items()):
            z.writestr(name,data)
            digest.update(name.encode()); digest.update(hashlib.sha256(data).digest())
    buf.seek(0)
    return (*read_zip(buf,correct),digest.hexdigest()+str(correct))


def read_processed_zip(upload):
    """Read TopSpin's saved 1D complex spectrum, without reprocessing FID."""
    import re
    with zipfile.ZipFile(upload) as z:
        roots=[PurePosixPath(n).parent for n in z.namelist() if PurePosixPath(n).name=='fid']
        if len(roots)!=1: raise ValueError('Expected one experiment.')
        root=roots[0]/'pdata'/'1'
        def read(name):
            info=z.getinfo(str(root/name))
            if info.file_size>200_000_000: raise ValueError('Processed file too large.')
            return z.read(info)
        p=dict(re.findall(r'^##\$(\w+)=\s*([^\r\n]+)',read('procs').decode('latin1'),re.M))
        n=int(p['SI']); sf=float(p['SF']); sw=float(p['SW_p']); offset=float(p['OFFSET'])
        if not 1<=n<=10_000_000 or sf<=0 or sw<=0: raise ValueError('Invalid processed axis.')
        typ=int(p.get('DTYPP',0)); endian='>' if int(p['BYTORDP']) else '<'
        if typ not in (0,2): raise ValueError('Unsupported processed data type.')
        dtype=endian+('i4' if typ==0 else 'f8')
        r=np.frombuffer(read('1r'),dtype=dtype)[:n].astype(float)
        i=np.frombuffer(read('1i'),dtype=dtype)[:n].astype(float)
        if len(r)!=n or len(i)!=n: raise ValueError('Incomplete processed spectrum.')
        scale=2.**int(p.get('NC_proc',0)) if typ==0 else 1.
        ppm=offset-np.arange(n)*sw/(sf*n)
        return ppm[::-1].copy(), ((r+1j*i)*scale)[::-1].copy(),sf,sw


def acquisition_metadata(upload=None,uploads=()):
    import re
    from datetime import datetime,timezone
    try:
        if upload is not None:
            with zipfile.ZipFile(upload) as z:
                names=[n for n in z.namelist() if PurePosixPath(n).name=='acqus']
                if len(names)!=1: return {}
                raw=z.read(names[0])
        else:
            raw=next(f.getvalue() for f in uploads if PurePosixPath(f.name.replace(chr(92),'/')).name=='acqus')
        a=dict(re.findall(r'^##\$(\w+)=\s*([^\r\n]+)',raw.decode('latin1'),re.M))
        result={'Instrument':a.get('INSTRUM','Not available').strip('<>')}
        if 'DATE' in a: result['Acquisition date']=datetime.fromtimestamp(int(a['DATE']),timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        return result
    except Exception: return {}
