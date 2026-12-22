#!/usr/bin/env python3
"""sunucu/colab_cell.py'den tek hücreli Kalam_Colab.ipynb üretir:  python tools/build_notebook.py"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cell = open(os.path.join(ROOT, "sunucu", "colab_cell.py"), encoding="utf-8").read()
intro = ("# Kalam · YouTube videosundaki müziği kaldırır\n\n"
         "1. Üst menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU → Kaydet**.\n"
         "2. Aşağıdaki hücrenin solundaki **▶** düğmesine basın (ilk çalıştırma 2-4 dakika).\n"
         "3. En altta çıkan **bağlantıyı** gönderin. Bu sekme açık kaldığı sürece çalışır.\n")
nb = {"nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(True)},
                {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
                 "source": cell.splitlines(True)}]}
json.dump(nb, open(os.path.join(ROOT, "Kalam_Colab.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("yazıldı: Kalam_Colab.ipynb")
