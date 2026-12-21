"""One publication style: real Times New Roman, 600 dpi PNG and vector PDF."""
from pathlib import Path
import os
import matplotlib
from matplotlib import font_manager

FONT_FAMILY='Times New Roman'
def font_files():
    roots=[Path(os.environ.get('HYLIN_TNR_DIR',str(Path.home()/'.fonts'/'Times New Roman'))),
           Path('C:/Windows/Fonts'),Path.home()/'.fonts'/'Times New Roman']
    names={'normal':['times.ttf','times new roman.ttf'], 'bold':['timesbd.ttf','times new roman bold.ttf'],
           'italic':['timesi.ttf','times new roman italic.ttf'],'bolditalic':['timesbi.ttf','times new roman bold italic.ttf']}
    for root in roots:
        found={k:next((root/n for n in ns if (root/n).is_file()),None) for k,ns in names.items()}
        if all(found.values()):return found
    return None

def apply():
    files=font_files()
    if files is None:
        matplotlib.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix',
                                    'savefig.dpi':300,'pdf.fonttype':42})
        return {}
    font_manager.fontManager.ttflist[:]=[f for f in font_manager.fontManager.ttflist if f.name!=FONT_FAMILY]
    for p in files.values():font_manager.fontManager.addfont(str(p))
    font_manager.fontManager._findfont_cached.cache_clear()
    matplotlib.rcParams.update({
        'font.family':FONT_FAMILY,'font.serif':[FONT_FAMILY],
        'mathtext.fontset':'custom','mathtext.rm':FONT_FAMILY,
        'mathtext.it':FONT_FAMILY+':italic','mathtext.bf':FONT_FAMILY+':bold',
        'mathtext.bfit':FONT_FAMILY+':italic:bold','mathtext.sf':FONT_FAMILY,
        'mathtext.tt':FONT_FAMILY,'mathtext.cal':FONT_FAMILY+':italic',
        'mathtext.fallback':'stix','pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','font.size':12,'axes.labelsize':12,'axes.titlesize':12.5,
        'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10.5,
        'figure.titlesize':13,'axes.unicode_minus':False,'figure.dpi':150,
        'savefig.dpi':600,'figure.facecolor':'white','savefig.facecolor':'white',
        'axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#4A4A4A','axes.labelcolor':'#222222','text.color':'#222222',
        'xtick.color':'#222222','ytick.color':'#222222'})
    return files
