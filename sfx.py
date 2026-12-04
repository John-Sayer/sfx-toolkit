#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sfx-toolkit 的薄入口，等价于 python -m sfx_toolkit.cli。"""

import sys

from sfx_toolkit.cli import main

if __name__ == "__main__":
    sys.exit(main())
