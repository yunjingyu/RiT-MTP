"""Create a redistributable SDK layout from the installed CUDA target."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import re

here = Path(__file__).resolve().parent
prefix = here/'build/install'
version = re.search(r'project\(RiTMTP VERSION ([\d.]+)', (here/'CMakeLists.txt').read_text('utf8'))[1]
paths = ['lib/rit_mtp.lib', *['include/rit_mtp/'+p.name for p in sorted((here/'include/rit_mtp').glob('*.hpp'))],
         *['share/rit_mtp/'+p for p in ('NOTICE','LICENSE','LICENSES/Basalt-MIT.txt','THIRD_PARTY_LICENSES',
                                   'assets/rit-light.svg','assets/rit-dark.svg','docs/README.md')],
         *['lib/cmake/RiTMTP/'+p+'.cmake' for p in ('RiTMTPConfig','RiTMTPConfigVersion','RiTMTPTargets','RiTMTPTargets-release')]]
files = {rel:prefix/rel for rel in paths}
files['tools/index_pack.py'] = prefix/'tools/index_pack.py'
guide = f"""[![RiT-MTP](share/rit_mtp/assets/rit-light.svg)](https://github.com/yunjingyu/RiT-MTP)

<https://github.com/yunjingyu/RiT-MTP>

# RiT-MTP {version} · Windows x64 SM86

Add the extracted directory to CMAKE_PREFIX_PATH. Link RiTMTP::rit_mtp in a C++20 host
with CUDA Toolkit 13.2. Bring your own model, per-model index and host adapter.

[Build and integrate](https://github.com/yunjingyu/RiT-MTP/blob/v{version}/BUILD.md)
· [한국어 연결 안내](share/rit_mtp/docs/README.md)
· [License](share/rit_mtp/LICENSE)
· [Notices](share/rit_mtp/NOTICE)

For noncommercial use, display the unaltered logo and project URL together.
Commercial use requires separate prior written permission.
"""

out = here/'build'/f'RiT-MTP-{version}-windows-x64-sm86.zip'
with ZipFile(out,'w',compression=ZIP_DEFLATED) as z:
    z.writestr("README.md", guide)
    for rel,p in files.items():
        z.write(p,rel)
with ZipFile(out) as z:
    for rel,p in files.items():
        if z.read(rel)!=p.read_bytes():
            raise RuntimeError('Package mismatch '+rel)
out.with_suffix('.zip.sha256').write_text(hashlib.sha256(out.read_bytes()).hexdigest()+'  '+out.name+'\n','ascii')
print(out)
