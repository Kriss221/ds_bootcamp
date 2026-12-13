from pathlib import Path
import subprocess,sys
from avito_i2i.cf_ranker import build_features,train
from avito_i2i.common import configure_logging
configure_logging()
root=Path('artifacts/cf_ranking')
assert (root/'train_3d/manifest.json').exists()
build_features(Path('artifacts/validation_-172800000000/requests.parquet'),-172800000000,root/'validation_2d',cf_cache=Path('artifacts/validation_-172800000000/wide_cf'))
train([root/'train_3d'],[Path('artifacts/ranking/train_3d/targets.parquet')],root/'selected_model',250)
subprocess.run([sys.executable,'-m','experiments.cf_select','tune'],check=True)
build_features(Path('artifacts/validation_-86400000000/requests.parquet'),-86400000000,root/'validation_1d',cf_cache=Path('artifacts/validation_-86400000000/wide_cf'))
import json
selected=json.loads((root/'tuning.json').read_text())['selected']
train([root/'train_3d',root/'validation_2d'],[Path('artifacts/ranking/train_3d/targets.parquet'),Path('artifacts/validation_-172800000000/targets.parquet')],root/'validation_model',selected['trees'])
subprocess.run([sys.executable,'-m','experiments.cf_select','validate'],check=True)
