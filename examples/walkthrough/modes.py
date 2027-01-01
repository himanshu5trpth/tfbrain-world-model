# modes.py
from pathlib import Path
import yaml
from tfbrain import fit

base = yaml.safe_load(Path("pump/config.yaml").read_text())
for mode in ("leaf", "none", "neural", "auto"):
    path = Path(f"pump/{mode}.yaml")
    path.write_text(yaml.safe_dump(dict(base, tree=mode, name=mode)))
    print(mode, fit(str(path), dry=True))
    obj = fit(str(path))
    obj.save(f"{mode}.tfb")
    print(type(obj).__name__)
