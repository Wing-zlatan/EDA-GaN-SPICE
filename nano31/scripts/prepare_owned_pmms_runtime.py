"""Load the vendor PMMS package unchanged with explicit owned-session startup."""
from pathlib import Path
import hashlib,importlib.util,json,marshal,struct,sys,zlib

ROOT=Path(__file__).resolve().parents[1]
SOURCE=None
TARGET=None

def main():
    data=SOURCE.read_bytes();cookie=data.rfind(b'MEI\014\013\012\013\016')
    _,length,toc_offset,toc_length,version,_=struct.unpack('!8sIIII64s',data[cookie:cookie+88])
    assert version==312 and sys.version_info[:2]==(3,12)
    start=len(data)-length;pos=start+toc_offset;entries={}
    while pos<start+toc_offset+toc_length:
        size,offset,compressed,_,flag,kind=struct.unpack('!IIIIBc',data[pos:pos+18])
        name=data[pos+18:pos+size].rstrip(b'\0').decode()
        raw=data[start+offset:start+offset+compressed]
        entries[name]=zlib.decompress(raw) if flag else raw;pos+=size
    pyz=next(v for k,v in entries.items() if k.endswith('.pyz'))
    assert pyz[4:8]==importlib.util.MAGIC_NUMBER
    toc=dict(marshal.loads(pyz[struct.unpack('!I',pyz[8:12])[0]:]))
    TARGET.mkdir(parents=True,exist_ok=False)
    hashes={}
    for name,entry in toc.items():
        if not (name=='pmms' or name.startswith('pmms.') or name in ('ModelingService_pb2','ModelingService_pb2_grpc')):continue
        raw=zlib.decompress(pyz[entry[1]:entry[1]+entry[2]])
        relative=Path(*name.split('.'))/('__init__.pyc') if entry[0] else Path(*name.split('.')).with_suffix('.pyc')
        target=TARGET/relative;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(importlib.util.MAGIC_NUMBER+b'\0'*12+raw)
        hashes[str(relative)]=hashlib.sha256(target.read_bytes()).hexdigest()
    target=TARGET/'vendor_main.pyc';target.write_bytes(importlib.util.MAGIC_NUMBER+b'\0'*12+entries['__main__'])
    hashes[target.name]=hashlib.sha256(target.read_bytes()).hexdigest()
    (TARGET/'provenance.json').write_text(json.dumps({'source':str(SOURCE),'source_sha256':hashlib.sha256(data).hexdigest(),
        'module_payloads_unmodified':True,'files':hashes},indent=2),encoding='utf-8')
    (TARGET/'owned_server.py').write_text('''"""Owned PMMS startup; vendor tool and licensing code remain unchanged."""
from pathlib import Path
import hashlib,json,runpy
root=Path(__file__).resolve().parent
manifest=json.loads((root/'provenance.json').read_text(encoding='utf-8'))
for relative,expected in manifest['files'].items():
    if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=expected:
        raise RuntimeError('Vendor PMMS module differs: '+relative)
import pmms.server as vendor
class OwnedLocalManager(vendor.LocalMeQLabManager):
    def _find_existing_meqlab_port(self):
        # Every caller must launch its own process in its specified port range.
        # No probing or adoption of another GUI/workspace is allowed.
        return None
vendor.LocalMeQLabManager=OwnedLocalManager
runpy.run_path(str(root/'vendor_main.pyc'),run_name='__main__')
''',encoding='utf-8')
    print(TARGET/'owned_server.py')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pmms',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    SOURCE=args.pmms.resolve();TARGET=args.output.resolve()
    main()
