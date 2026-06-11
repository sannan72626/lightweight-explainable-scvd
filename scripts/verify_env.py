"""
Environment verification script.
Prints PASS/FAIL for each required component.
Run before any training: python scripts/verify_env.py
"""
import sys

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
results = []


def check(name, fn):
    try:
        msg = fn()
        print(f"  [{PASS}] {name}: {msg}")
        results.append(True)
    except Exception as e:
        print(f"  [{FAIL}] {name}: {e}")
        results.append(False)


print("\n=== Environment Verification ===\n")

# CUDA
def cuda_check():
    import torch
    assert torch.cuda.is_available(), "torch.cuda.is_available() returned False"
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return f"{name} ({vram:.1f} GB VRAM)"
check("CUDA + GPU", cuda_check)

# transformers
def tf_check():
    import transformers
    return transformers.__version__
check("transformers", tf_check)

# peft
def peft_check():
    import peft
    return peft.__version__
check("peft", peft_check)

# bitsandbytes
def bnb_check():
    import bitsandbytes as bnb
    return bnb.__version__
check("bitsandbytes", bnb_check)

# accelerate
def acc_check():
    import accelerate
    return accelerate.__version__
check("accelerate", acc_check)

# captum
def captum_check():
    import captum
    return captum.__version__
check("captum", captum_check)

# imbalanced-learn
def imblearn_check():
    import imblearn
    return imblearn.__version__
check("imbalanced-learn", imblearn_check)

# scipy
def scipy_check():
    import scipy
    return scipy.__version__
check("scipy", scipy_check)

# purechainlib
def pc_check():
    from purechainlib import PureChain
    return "purechainlib imported OK"
check("purechainlib", pc_check)

# solcx
def solcx_check():
    import solcx
    installed = solcx.get_installed_solc_versions()
    assert installed, "No solc versions installed — run: python -c \"import solcx; solcx.install_solc('0.8.19')\""
    return f"solc versions: {[str(v) for v in installed]}"
check("py-solc-x", solcx_check)

# .env / private key
def env_check():
    import os
    from dotenv import load_dotenv
    load_dotenv()
    key = os.getenv("PURECHAIN_PRIVATE_KEY")
    if not key:
        raise EnvironmentError("PURECHAIN_PRIVATE_KEY not set in .env")
    return "PURECHAIN_PRIVATE_KEY loaded (value hidden)"
check(".env / PURECHAIN_PRIVATE_KEY", env_check)

# config.yaml
def config_check():
    import yaml
    cfg = yaml.safe_load(open("train/config.yaml"))
    n = cfg["num_labels"]
    classes = cfg["vuln_classes"]
    assert n == len(classes), f"num_labels={n} != len(vuln_classes)={len(classes)}"
    return f"num_labels={n}, classes={classes}"
check("config.yaml consistency", config_check)

print()
passed = sum(results)
total = len(results)
status = PASS if passed == total else FAIL
print(f"=== Result: {passed}/{total} checks passed [{status}] ===\n")

if passed < total:
    sys.exit(1)
