"""
رسومات استكشاف البيانات (EDA) لمشروع تصنيف Iris.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils.config import FIGURES_DIR


def plot_species_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """
    رسم بياني لعدد العينات في كل نوع من أنواع الزهور.

    Args:
        df (pd.DataFrame): البيانات، لازم تحتوي على عمود 'species'.
        save (bool): لو True، يحفظ الرسمة.
    """
    plt.figure(figsize=(7, 5))
    df["species"].value_counts().plot(kind="bar", color="seagreen")
    plt.title("عدد العينات لكل نوع")
    plt.xlabel("النوع")
    plt.ylabel("العدد")
    plt.tight_layout()

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIGURES_DIR, "species_distribution.png"), bbox_inches="tight")
    plt.show()


def plot_pairplot(df: pd.DataFrame, save: bool = True) -> None:
    """
    رسم Pairplot يوضح العلاقة بين كل زوج من الخصائص، ملوّن حسب النوع.

    ده بيدي فكرة سريعة عن مدى سهولة فصل الأنواع عن بعض بناءً على
    القياسات المختلفة.

    Args:
        df (pd.DataFrame): البيانات، لازم تحتوي على عمود 'species'.
        save (bool): لو True، يحفظ الرسمة.
    """
    pairplot = sns.pairplot(df, hue="species")
    pairplot.fig.suptitle("العلاقة بين خصائص الزهرة لكل نوع", y=1.02)

    if save:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        pairplot.savefig(os.path.join(FIGURES_DIR, "pairplot.png"), bbox_inches="tight")
    plt.show()
