"""
Deploy VulnerabilityLogger.sol to PureChain testnet.

FIX #1 — ABI persistence:
  After deployment, the contract ABI is saved to results/logger_abi.json.
  inference_pipeline.py loads the ABI from that file at runtime.
  This eliminates the undefined LOGGER_ABI constant from the original spec.
"""

import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from purechainlib import PureChain

load_dotenv()

CHAIN_ID   = 900520900520
SOL_PATH   = Path("contracts/VulnerabilityLogger.sol")
ADDR_FILE  = Path("results/contract_address.txt")
ABI_FILE   = Path("results/logger_abi.json")   # FIX #1


async def deploy():
    key = os.getenv("PURECHAIN_PRIVATE_KEY")
    assert key, "Set PURECHAIN_PRIVATE_KEY in .env — never hardcode keys"

    pc = PureChain("testnet")
    pc.connect(key)

    status = await pc.status()
    assert status["chainId"] == CHAIN_ID, (
        f"Wrong network. Expected chainId={CHAIN_ID}, got {status['chainId']}"
    )
    print(f"Connected to PureChain. Block: {status['blockNumber']}, "
          f"Gas: {status['gasPrice']}")

    sol_source = SOL_PATH.read_text()
    print("Compiling and deploying VulnerabilityLogger ...")

    factory  = await pc.contract(sol_source)
    contract = await factory.deploy()   # gas = 0 on PureChain

    print(f"Deployed at: {contract.address}")

    # Verify deployment
    is_contract = await pc.isContract(contract.address)
    assert is_contract, f"Deployment failed — {contract.address} is not a contract"
    print("Deployment verified ✓")

    # Persist address
    Path("results").mkdir(exist_ok=True)
    ADDR_FILE.write_text(contract.address)
    print(f"Address saved → {ADDR_FILE}")

    # FIX #1: persist ABI so inference_pipeline.py can load it without recompiling
    abi = contract.abi if hasattr(contract, "abi") else factory.abi
    ABI_FILE.write_text(json.dumps(abi, indent=2))
    print(f"ABI saved → {ABI_FILE}")

    # Smoke test: call count() — should return 0
    count = await pc.call(contract, "count")
    assert int(count) == 0, f"Unexpected initial count: {count}"
    print("Smoke test passed (count=0) ✓")

    return contract.address


if __name__ == "__main__":
    addr = asyncio.run(deploy())
    print(f"\nReady. Logger address: {addr}")
