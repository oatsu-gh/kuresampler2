"""kuresampler2 の UTAU 推論 server。``hifiserver.py`` の helper を使い、Resampler だけ差し替える。

上流の ``models.initialize_models()`` (HiFi-GAN、HN-SEP) は使わないので呼ばない。
"""

import logging
import sys
from pathlib import Path

import kuresampler2  # noqa: F401  # PyTorch なしの設定。config の import より前
from hifiserver import (
    apply_managed_runtime_config,
    get_lock_file_path,
    parse_server_cli_args,
    write_locator_beacon,
)


def main() -> None:
    """Lock を取り、``patch.apply()`` してから上流の server を起動する。"""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    args = parse_server_cli_args(sys.argv[1:])
    if args.register_only:
        write_locator_beacon(port=args.port, managed=args.managed)
        print(f'Registered locator beacon at: {Path.home() / ".hifisampler" / "server.json"}')
        return

    from backend import server
    from config import CONFIG
    from filelock import FileLock, Timeout

    from kuresampler2 import patch
    from kuresampler2.config import KURE_CONFIG
    from kuresampler2.vocoder import get_vocoder

    lock_file_path = get_lock_file_path(port=args.port)
    try:
        with FileLock(str(lock_file_path), timeout=0.5):
            apply_managed_runtime_config(
                CONFIG, managed=args.managed, idle_timeout=args.idle_timeout
            )
            write_locator_beacon(port=args.port, managed=args.managed)
            logging.info(f'kuresampler2 (managed={args.managed}, port={args.port})')
            patch.apply()
            if KURE_CONFIG.synth_backend == 'wavehax':
                get_vocoder(KURE_CONFIG.wavehax_file)  # 最初の音を待たせない
            server.run(port=args.port)
    except Timeout:
        logging.warning(f"Another instance is running (lock '{lock_file_path}' is held). Exiting.")
        sys.exit(0)


if __name__ == '__main__':
    main()
