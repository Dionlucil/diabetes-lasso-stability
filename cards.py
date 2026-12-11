import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("cards", exist_ok=True)
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"; TL="#2a9d8f"; GD="#c9a227"
SRC="Data: diabetes data, Efron, Hastie, Johnstone and Tibshirani (2004), 442 patients"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,200,sub,17.5,GREY)
    T(f,65,1032,SRC,12,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
d=pd.read_csv("data/diabetes.tab.txt",sep="\t")
S=pd.read_csv("results_cv.csv",index_col=0); P=pd.read_csv("results_stability.csv",index_col=0)

f=card(1,"Which variables does the lasso keep,\nand would it keep them again?","A sparse model picks a few predictors. How much of that choice is luck?")
for x,big,small in [(65,str(len(d)),"diabetes patients,\nno missing values"),(385,"10 variables","age, sex, BMI, blood pressure,\nsix blood serum measures"),(735,"1 outcome","disease progression\none year after baseline")]:
    T(f,x,330,big,34,OR,"bold"); T(f,x,415,small,16,INK)
a=axes(f,[0.12,0.2,0.82,0.31])
r=d.corr()["Y"].drop("Y").sort_values()
a.barh(r.index,r.values,color=[OR if v>0 else BL for v in r.values]); a.axvline(0,color=GREY,lw=.8)
a.set_xlabel("correlation with disease progression",fontsize=13); a.tick_params(axis="y",labelsize=12)
T(f,65,975,"Two questions: does a sparse model predict worse, and is its variable list stable?",17)
save(f,"card1_question")

f=card(2,"Method and equations","Lasso regression, penalty chosen by cross-validation, then 500 bootstrap refits.")
def H(y,s_): T(f,65,y,s_,19.5,OR,"bold")
H(255,"Lasso"); T(f,65,320,r"$\hat\beta=\arg\min_{\beta}\ \frac{1}{2n}\sum_{i}(y_i-\beta_0-x_i^\top\beta)^2+\lambda\sum_{j}|\beta_j|$",22)
H(400,"One-standard-error rule"); T(f,65,470,r"$\lambda_{1SE}=\max\{\lambda:\ \mathrm{CV}(\lambda)\leq \mathrm{CV}(\lambda_{\min})+\mathrm{SE}(\lambda_{\min})\}$",22)
H(550,"Out-of-sample fit"); T(f,65,615,r"$R^2=1-\sum_i(y_i-\hat y_i)^2\,/\,\sum_i(y_i-\bar y_{\mathrm{train}})^2$",22)
H(695,"Selection frequency over B = 500 resamples"); T(f,65,760,r"$\hat\Pi_j=\frac{1}{B}\sum_{b=1}^{B}\mathbf{1}[\hat\beta_j^{(b)}\neq 0]$",23)
T(f,65,875,"Variables standardised. Compared with least squares and ridge using\nnested cross-validation: 5 outer folds x 10 repeats, with the penalty\nre-tuned inside every training fold.",17,INK)
save(f,"card2_equations")

f=card(3,"Under the one-SE rule, four variables stay.\nThe rest come and go.","Share of 500 bootstrap resamples in which the lasso keeps each variable.")
a=axes(f,[0.15,0.2,0.80,0.53]); o=P.sort_values("selected, lambda_1se").index; yy=np.arange(len(o))
a.barh(yy+.2,P.loc[o,"selected, lambda_min"],.4,color=BL,label="lambda at minimum CV error")
a.barh(yy-.2,P.loc[o,"selected, lambda_1se"],.4,color=OR,label="one-standard-error lambda")
a.set_yticks(yy); a.set_yticklabels(o,fontsize=13); a.set_xlim(0,1.05); a.axvline(.5,color=GREY,ls="--",lw=.8)
a.set_xlabel("share of resamples where the variable is kept",fontsize=13); a.legend(frameon=False,fontsize=12,loc="lower left",bbox_to_anchor=(0,1.0),ncol=2)
T(f,65,975,"S1 and S2 correlate at 0.90, so the lasso keeps one or the other, or neither.",15.5,GREY)
save(f,"card3_chart")

f=card(4,"Results","The predictions are stable. The variable list is not.")
T(f,760,262,"out-of-sample R²",16,GREY,ha="right"); T(f,1015,262,"variables",16,GREY,ha="right")
rows=[("Least squares, all 10","OLS, 10 variables"),("Ridge","ridge, CV lambda"),("Lasso, minimum CV error","lasso, lambda_min"),("Lasso, one-SE rule","lasso, lambda_1se")]
for i,(lab,k) in enumerate(rows):
    y_=320+58*i; T(f,65,y_,lab,19); T(f,760,y_,f"{S.loc[k,'R2_mean']:.3f}",22,NAVY,"bold","right"); T(f,1015,y_,f"{S.loc[k,'vars_mean']:.1f}",22,NAVY,"bold","right")
T(f,65,605,"The one-SE lasso uses 4.4 variables and gives up 0.03 of R². In 500\nresamples it chose 35 different variable sets; its full-data set of five\ncame back only 21% of the time.",18,OR,"bold")
T(f,65,785,"Limits: one sample of 442 patients, correlated serum measures, and\nbootstrap duplicates push CV to a smaller penalty. Nothing is causal.",16,GREY)
T(f,65,910,"github.com/Dionlucil/diabetes-lasso-stability",24,NAVY,"bold")
save(f,"card4_results")
print("ok")
