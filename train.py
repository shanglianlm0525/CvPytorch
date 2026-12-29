# !/usr/bin/env python
# -- coding: utf-8 --
# @Time : 2020/6/10 15:45
# @Author : liumin
# @File : train.py

import argparse
from runpy import run_module

if __name__ == '__main__':
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--setting", required=True)
    options.parse_known_args()
    run_module('trainer', run_name='__main__')
