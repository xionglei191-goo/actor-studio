"""Mandarin Articulatory Phonology, Dynamic Coarticulation & 4-DOF Lingual Trajectory Engine.

Implements deterministic Mandarin text -> Pinyin -> Biomechanical Articulatory Gestures
(Browman & Goldstein task-dynamic tract variables) with:
- Embedded 20,902-character CJK + polyphone Mandarin pronunciation dictionary (zero external deps)
- Exact Putonghua phonological restoration (yu/ju/qu/xu -> ü, apical dental -ɿ vs retroflex -ʅ vs palatal i)
- Independent labial, labiodental, jaw, and 4-DOF muscular-hydrostat lingual stiffness blending
- Anticipatory lingual coarticulation during bilabials (前瞻协同发音) and anticipatory lip rounding
- Dynamic 11-frame acoustic-envelope alignment, speech-rate undershoot, prosodic hyper-articulation,
  and audio-only spectral-formant fallback.
"""
from __future__ import annotations

from runtime.lingual_onsets import APICAL_CONTEXTS, ApicalSchedule, SCHEDULE_WIDTH

import base64
from dataclasses import dataclass
from functools import lru_cache
import lzma
import re
import unicodedata
import numpy as np

from runtime.features import AUDIO_DIM, FPS
from runtime.labial_timing import LabialTiming, calibration as labial_calibration
from runtime.labiodental import LabiodentalRelease, labiodental_cues
from runtime.rig import FACE

ORAL_SLICE = slice(22, 51)
ORAL_NAMES = tuple(FACE[ORAL_SLICE])
ORAL_DIM = len(ORAL_NAMES)
ORAL_INDEX = {name: idx for idx, name in enumerate(ORAL_NAMES)}

TONGUE_NAMES = ("tongueTipUp", "tongueBladeArch", "tongueBackRetract", "tongueDrop")
TONGUE_DIM = 4

OFFSETS = np.array([-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4], dtype=np.int64)
CENTER_POS = int(np.where(OFFSETS == 0)[0][0])  # index 6 in 11-frame window

_CJK_START = 0x4E00
_CJK_END = 0x9FA5

_TONE_MARKS = {
    "ā": ("a", 1), "á": ("a", 2), "ǎ": ("a", 3), "à": ("a", 4),
    "ē": ("e", 1), "é": ("e", 2), "ě": ("e", 3), "è": ("e", 4),
    "ī": ("i", 1), "í": ("i", 2), "ǐ": ("i", 3), "ì": ("i", 4),
    "ō": ("o", 1), "ó": ("o", 2), "ǒ": ("o", 3), "ò": ("o", 4),
    "ū": ("u", 1), "ú": ("u", 2), "ǔ": ("u", 3), "ù": ("u", 4),
    "ǖ": ("ü", 1), "ǘ": ("ü", 2), "ǚ": ("ü", 3), "ǜ": ("ü", 4),
    "ń": ("n", 2), "ň": ("n", 3), "ǹ": ("n", 4), "ḿ": ("m", 2),
    "ế": ("ê", 2), "ề": ("ê", 4),
}

_PAUSE_CHARS = {
    "，": 4, ",": 4, "、": 3, "；": 5, ";": 5, "：": 4, ":": 4,
    "。": 7, ".": 6, "！": 7, "!": 7, "？": 7, "?": 7, "…": 6, "—": 4, "\n": 7,
}

_INITIALS = (
    "zh", "ch", "sh",
    "b", "p", "m", "f",
    "d", "t", "n", "l",
    "g", "k", "h",
    "j", "q", "x",
    "r", "z", "c", "s",
)

_VOCAB_B85 = (
    "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;2XRQj$Hr+A5`>>s46>^5QK>VM9I@nw8-;|4p)<^_9}^@1kKun!ukee*tZ}~8v2#mJ?~~p"
    "4u{$CAuQ>elHA)U-rli7*T42KB9oODs<I24ksYN(ecJc~B!-hI8wDi8ri+zLX)d$`JMYFKd2K|+5_IiS4$jw6#HiJ`&C35UIHx-M"
    ");vOz+PLA3O5KRH${W`W`aDle{D^k-jo|A}+rf;6c?R%W-|BBJ07oQz6&$Z7T(a}g{)^?|ngq;Sx82JPh0{Vng$ro-f|KfM_C}v3"
    "7_!AkI`%Q<K&L0ngjNd8_>R8iNsX)E2nuyi*-I2Pu*tvcrXJX7X(W&GmQc@7H0Hgfg0*nM0_!Iq;v%0OHEow`M@cA8+g64w&XEjX"
    ">fwZOgy3Zl;D$(VmVvXIeWCAYx6Aj<GC@xQi&;-t$ApN^pn6Q+xiLkJvjul<K6g$d9WY0=tn|f4+HS7SNynq7?IxpE$Vf2Lcro*g"
    "9+-Eq+F=~~Hi6LJ-~JNG(C}DbW+IeE>K8F+S99$RFoQ;Umwk%vjY1TC0`b%Cdtkjwxl9!Qg+(DV%<;hrOo5dN#H}q-d4+5F^gx~Q"
    "qwi7UDj|{<Lc<B7fE;*?7~hfO<XKL0aX3)G;^yKf`462oBjxV-bcr@YdY0Q^T52hb$mS2M(hdl%e~WLJ1Uj6h1t`CFqux{SZ~r^G"
    "VC>VV&siwDgW;cOw2)-R<~C73(>}N+VI-GDUZthVU<=&L!c3TY_=1ap)v7x>I~Jy-vhZ%oUluJ7G^H$DO|14=WeGU%FqYPA6-th8"
    "ytBScH5oN6t%_HBH$?ezP<|df_}5v5WztA@j(u<zmGBez5Il6+CyrWlmIQwT7ACR#VsQ3NJlnT@yN;J+Vn#~P7=DbyfNwsQa~qRf"
    "MU0A>mDr88w=+)dgr@CG`QnonKs}{vGA#ziT2}%C;c`FuP=7v5!=8HZg{e{fIWQ$oMvs&S*LPvcguqODOV2`d9J%wwto`aOR{1|*"
    "7ui4zU{)bX`pnnnP9o}Q7q!-a^Jz4yW##MFt)qxBS_F@xU<?f4o$5x`?;=;t0KA&aY!6pIuuI+fh(-(#3YTvns{#c86+tf!XiAM6"
    "bc!XF<qc``iP1r@=UuXE$H(h@P*is-A?I_(yiW4+4v|I@_q6-CEt{t87veiz*{u!e)E1>n^3y1oGDqWLHAja)OMOZ|aUx|Gff_ZE"
    "<Cg)g_=0Ys<sqOXoZ`I%%aaish8yX};9sht)F4x3MbwSqs9*7~m-S0*<lfRpQ7$6wxA(?JxYzkv9UD@AYpqlX2x{BVLHg4C3IZci"
    "3;iO7W%Jv;bh`-kc2D6pf*>KqZ@L?*X^jBJE5f627Uq0cr=LQ3oWQkKIKYpR;&Y0`-jenOeB~xR3B%TQP&FmW871*z0<2y7M*ZbM"
    "!v!fA@<3QUUF-&)$-Z1oewca{C6qK=VW@Wx^cdy8#ovW+MGCGT#FD!Kb?XU9IhK<evVzebVN>I35^t3zzr19nGNBFdlXY8~_B{0z"
    "*)PWZu;yFyjm~4N7ko)%9)^(;8W1*8EPhS;Gu10c9nM>@xcrVL-WL0J^5r!U+Z`OXl;+-73%QPUqMdAFJ0ttVja)b;;fm{cJ@Ckr"
    "#c^`0X{OD`(nOrEAjXv5{U{(Jn+g;hkV?9L_Ph_P+E#{dfy<I<ajC|(shaHk7kkxjA>E0V>pGlsD-%;YIX0ii9~MAeDHas3V-@kr"
    "gIJc_VR__(8wIq!Q$9rExER7F{11z2AcQs}&1fu8P0YqOWS)FP^aKu2v?XWB(>C<-NIM5hEB%_am+;G_k(}^()TJx!P6foIa9=kF"
    "B;SF^4pbDJRvxR%w=uJknAF0k_-D3FdnuBZU*}OQN&%1>R181WvVcUdz${710%bFp0v)X6UQaxV@%)nxkN=6vk1}6^&PfJ7F)sag"
    "nBe(7hp9{R5OC*0Q+zBI_BE1l?>(eG6{ut1Zwk3maFiK}2O_AWSSIZQbJCUt*_HX?J-oFJJ|UxNLv?%NgLa(qHrC5nrQmLZ%F7YT"
    "&@Ma5`uA6F1_?z^>U4^rljCxp;Ot?UcTIM-Eb;M+^HF>IZ?JT$>5>vS63hw?G-4F-w>{30nKw)r^B;{1Aup+GJ7~sHpp*Dx5{GF)"
    "BrlfETcoX1g{f!_wNM2z!U8d&w2P#bV_Cr3>tBsc955KE)Xp=0l<55U$gsqqFHiec&4e|aw=9({HuR<Dg)er|;iXZjQlSbQzxbu!"
    "Koaw)J2k+~WSW<#yBG5+B66XqgWCqEMZpRxoL~=OTNeF-S537nm!F=Q`^h=?RVGUtj8x5pD&~%rU&hQ`qIub?-^?3H&~bM~i>LXq"
    "QzQgV&id8ktIJt9DAWpaCkR(=YkB;sxy3?co-~gyw*F8_up`<0?(z+tqFDg$4{Rd`-0kQdGb&Nv4WC8$^CCnlQ5a|pjie&OagOH0"
    "cW)Pocij6@&ds(475e87?hbuyJSor#PuutX?hXjL`vrlLzuRS!n3&Qoc#lwVy!Hawe)jPSCV5&*L#!VZF2C#eJ93`J8)dRZ8>8XT"
    "71R6{0C#{L|1{Oy^MTev*kc!US%@VJP=F&1`7K(Ye$cN-Uh}6fthiN8%Zi8R=v#x{BKg1&R~xa-_EzH=htjNsL&o=-X3dt`<z{HV"
    "?KB$`Y<SLypRJ)s`xkk}k?j#ps(K*&1c&}!sqwKjewzl?b07+{L?PC;06a66{W<oPmWhsBCi6RNFFL?m&%>y>5AprvLV<}s)Di23"
    "sBR#~yxp4MjmQnDJ*OEMLwu~7&M>PDb56$a>UyeFYtC5P7ZOPH;h5SN%%v;m+)?DRI)}|$D-IrSjUIAB`?^+Ys>|12-KK|D^IRew"
    "66T{)+KcZY#_rfd#KfmW541ARs<p#BE>l6024i{@+Fe!F4Q-6a^A*zjId(@ApDOIY|7bYjx_l5NSS;?ob+l@EVs#qs!aduPz7$Q<"
    "6H3pB0m*(Jfs&t+cVWu-s`6>=s|ox#*m_E*>VqC~`w<ZS03Q#%(sXw(WAx^%A(Y|_an5TG3Ci}apaQHxSQVPTf0mEaTWG@jbK^*7"
    "Kf5ZK2_7j?pTblSZH&;O;CsL9gc3C+@@esG>1@Gf67e@@sacH~G#2%i<qD*m0rRR=KWJX85b6uw89AF(HvP}#OCG+~KYfC575c}9"
    "B6OCtlR6qVsy}&VhCjZx_OUeLN83!}+8<{c-1^hqMW`3lNGt5%|HUY{H{sc)OEdDNV-QrGthu31>f0FsGk9#aYW+Wa@Af@6Yj78l"
    "$Yr{yx{wdjRJB*)mYj5Szum2O1kZS&?{uD$aV?_zxceHS8Fp^Vg<ma>xJEWjSh^R6mJC`j@UMUW_R7aMtyG$jyfTWk!^IDx?YxGg"
    ";|tR;(`*w%A9I_R(E;U`(Yua}ET%d|EDncJNS4?%*RNuD9|~_)<9UIz%i>3XWaYx}=rnD{-iEva!kYCBgcPfCNasN9QhJC|n2(D_"
    "Nub$!Z-{lprJt7dScx)Sa8-7v+oftlv*6g0mq%0FHV=+ueUuE?VA4-Uo&bo?lcp-l2w$O`)YC|o;;yh6)b^R{wrf?tw60g;UCP)6"
    "^TjDzG)^b<tZ!CLGi7Oy-|GOH{#n|EVsHU0+gsOz^_^fGnigz1lQkeQY(?l}umIJu)s+rbQTFR8ZBW4}6g1ChN?gq&FWH5zr>KdH"
    "9URUsK8M`z&l5M&rlzmaeQVe64~d&A=mHs-UroI*$@>>B`1CuRdk>X|FCsnGl>7K<^G>)FrIxJ*zmrrEDvPC(YRMw%@E3OS<;|iV"
    "8Hq6d2FQ6941#OPcoc}AAG<=^y6%h!aQ(Cpjw7`B*7EbQd5IP5%F&OB@~+qH!?Wbar*QUcp|y_wG&mPzNYfjfVK*szf}-iw#X%Ls"
    "lyoiA8Zvp%3sk1<6l8#<T&HFdA+)X`iPh$T92%!JZ;Hyz*LVRpH3Hf>UU(^<9&Kk$G|#`{68yBRM|}=3w1*5@rz;RN3HQWz<(3?G"
    "zxsd$MmtTnu?lVqAiD6=IU?mOLDq|XDoESbnc9b>M$AD1!s`qc<HlpAd5y#l%^#uFth?ZlB2l1DED00LVZH*DRsk#&W&Z(fp<2Q}"
    "mnS(alHxpNu*Tq`OzUWS%cO#5APN1lXX1yqk)Ra7o?g-Lv=xBLET#c*fB*mh+MYvX7xm6@00F8Qy*B^=^mZQDvBYQl0ssI200dcD"
)

_CJK_B85 = (
    "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;G;`zVO;<KfBtmGV&8#77Y?C2N$8OkCc<cUgzINkuf?hy)Y*}mC2H(Ss==%H!EIq?S!|ye"
    "q6qHiz6NRwq6|uieku8;e8%bMk&^eQFdW&itzXWPnN&=*$8Q4=LbKg-?$CWRmmd(+Lv?)^65M?{cFu9L-AIfi<gY1jF+c|na}#@a"
    "`Z?T-CRaeI;c3@+RJEH4W&kq|d@T1F?CMq+-IB>13+v@XL_vNe8y@A(8851G&1igxA%P`bS)rIDK8iJ9bTGRITtWYC5No|pqe_%1"
    "(}k39s8^&4m;p=JV8eVMMxgrlYoA;<_b*LWidRC7F@Zi3YMcMcE&zg&!FIg51?fDz^&K?Sd9f`?hJx;w{6a(zQ9QBzYh%*b;<e0-"
    "EXKPP`oT~YQwyiVIV(1k*sbX{%oh=@oLk95fr%v;>d<XrGSOX_zG$=7xQhb3y3B#V;X*pj=Z#`G(z9|f7`Oyq#O8I-2OG*U6$sZM"
    "w|nSp6P%`-1vp=bW6Ii!B)t>x4CHZ-%;*K7&{gYiJF{pH)pw25Q0At9ZIQ1H@E(kqx@hjDI-La`@WxP^mKuTHMC7cn0&+69%tAf="
    "qpf`xKmF;R3CqSGI-%iu)I7tn*w@gC-P7u&XADn{8by5GX#W<c?}SN+4CthGdD@V8=gnP#3?Yi-f&0K$1yX#7+|($2DEt(BSeJq|"
    "-qYYIi`PKAvo(h9-`6qJ?=JmQE{%BaUewlWW(~z@Be_y}Esv2d8WD71gR)b}Y=nT8n2{`TX?ZlS#aIl6r1c#XwmCd(e7oRhDFVz3"
    "ctz2Z;WC32JVl$}y?fMc#+bG%7Bw*7%kgLSzI=VzLsGO?MpznbBt0+Qngli~r0#HAGr7(+o_&Zx`%@t>l)AHN=>+(l@GdC5VfU)="
    ">{kzAvgkFmneLEvrk+7_yW7fDBFG5^yG=SDD|AX_)#J%DN8P2MM-N^5G1*7=H-mSp^3t+`4K!wA)O|Bmkn8wWvZgW$32hnL?HQ)a"
    "Lc7U{=-4Z9A?0b7pz=1ULw@S%RH%fG3bvyV24Hs32`#C4MXO$ukyFy)!dr?L`nxerXD3gA&)d21FOQ1UU@4yFjxYJe$9OrybFlLy"
    "&;{MGwrp9?Zcbr*;?ntQymuvIC}2{u2GB@qeufwTU|W~}^3$u{^T~E=XW9M!a!FV)IGg<Y(%c#io<#njNPNpWLM9VE$v(#&H2nq|"
    "m#R0H@DmYyIG^6Er7u>bXm~lKQJ{Ug0yb!_)wV1{wB8R84*`*k2j}kyHIWu(&(5i~T-(VR%h?8`d=L5jT1)7MFsGDMP`;ugK_%|J"
    "I7qM02Vu5bHTR7DyR2xH%zxxGUBnqdvrSfdyEs}O4bo6My{M+Z-A&Xhq36>NdgJb&8bbQrIIXN=mUFsNfLEx!GYivba1R39`6Ro8"
    "J7cN&h;HO{?^LeaE35fmLL@YNJE$%7YS#Te#tg7uq+OSX*7ga>Pe4+Qvx02ignJ{!NW^o5cwO=0)x|l!q^xG()Ac?dG)Nle*Cpj7"
    "w;~(lGcm$admlfz#Ld{G>90<auPYakkLEF$axS)7+nXYzCMS!}%-2UnrnL^mOAyawV38Y+%arelx~X}%4WBriI8vo0=hmFeD_T(("
    "I^yHWxY(D@l^fVsZg-chE^?7#lrV~PB6`(?e>vjRJ=jcNfD$CmOwSWAFFWi??@=gg7k4NyZyzk60xKwso!U#7ojqaBt_fz0UZmBn"
    "k38_U<wS5?kxLVvH2qFVVBGRuGPl5tosaa7$B%7kmWfk@Me=+8(gGPG+MW-|Zi0khsQZk?`*=6hIXM5@M-7;{hY)yvsS6s&!nVb2"
    "F#k_IV*KN{7@(rmatb1T)-hc(#E!Px-w*~E3ed*bYoiSeMYZY*GX}!beCV_YF0<-3iM>vDaS4H`3HleqtqMNHh@tfg&WlwU#Lmx*"
    "r0vuh81N@3sRVMCS!G&!yS*3Hh}y=<FMgCvrpj!wnMg3%k%RgXfmSt<Y7PNP@Ol7CeJ)GE%PY#Z>b!Fwo4@|}EDshwH6^qScOfi^"
    "Dj_L>ZHa+)pSP#=7__UM7cs!l8E3*(U{G%gul`rSJRUDK%>*76CK`Si6&D2*sd~~u!~N(6LHQeDW|Qz;yI6IP&TB%W;RveNwjTbp"
    "iGBeROl9SVb6I5T=D@bO!AxPCZ$GZ=Q<RYrkWv{y(E{)kPJtSEg#3sU^{0|ken*Du9+X5e>~dSNj5e7?nVh*5WGHxnyH&w^h0-t="
    "x-pj#?Ylb5GoCj_E}JVw=tJl9k!vtdr18)OR$my;%S2-|JVv6@PFz^jt8Gr2dod+>Z)~YL82K0Qno+)>d~egY#416PsU5MQzW@>n"
    "UXm;Cx)1DM7p)uqFhErHzjN<sV$!VDQnS$8<!2}4G8{+Tvec=`49ibkyQp=e16Y<gk@FJW(3+ge#sut&%{N5DG>M;yQyf73xx#o_"
    "ZPN5f`$?7mTPu&ogAD}x!ZR<ou*qHFEls>$3lhZ;*NJzt=YaZ5>;lQ9DeP<mmFcV|ZPq^Ts?HiM2D61=gDHxC5G|(U+WI99pk?uZ"
    ">|uo~idvhW#!`*n6mStzXkm)e7@|h$?>B8LlR0>yJP4>QQ2lhr>vJDB@Rx)lfg&it1Hr{(l%>-ooEF=sUc@Ve5+{jX=K`t<QLg{G"
    "E3Oz6_b|P5q;OjQMo_u%STNHLadWGNpbjbs@z_^gFrNGv4;tYhG~wD`x}INNnu7pZs8Q?!{H0i1%FV6gI&`|1eFqZ($-(~Lpv4X`"
    "_=g&h!^L2`<FC8u!^%k9VQ!`t_A1KXXYv;WXJI}*BMcTEY3TX6Q+npJBxEp;R(Hd~LVV-J=6qb8K7x%4B(ISi%wXN(c6|32!jp+G"
    "Xs=|YgnPI|S(=YWT>pB~FZ4{sgv*<gJ{cJq{`4d{wf*mM_i?JAKv?6HHd0aWdEdMd;h{fBB5Iin;8*9`_mJ_s7aDmz84^I_U2(!P"
    "qc_~7Q#~Q>K`Q$&gmpE}ESIT>iJ&2?h_)k|Y6ir#EJ=vB6^IZ~8V-uK42wvDJS>go9TX+(9ADxg%xn7Y)OCRh8WX~;!@jJmQ0)|a"
    "g6W`Vd;Y}P^}P_3CR<7_J&Ko6J-h-=L2FH+yRPq^y3eKy422R9OQ%;q>xKsiL-3H|u`rMJq<-IglgbG<wRtKCGm~_D_ZAK(cI1fE"
    "G77p9L-QE)ZcNqJnS=D~&j2@w6c?ykY*_#}ZA^Ur^+M)o{#kN9@}JLNcZ)P~u{M<_4edh$XT<-aIfCKhO1Zlz1Qs<WaM&k_K#$+7"
    "lT_h944{{58WzpQzd~k74LoE(op0A&3|Fuq080e!ElZbdESF|E4CoFNJE8sF&pQpzBta1sTV@Gc=c3^8@sKi?Ag`G^8YCcP(!^LY"
    "!zr9~)ri+W9`X#RE(@N>O=4n)wx>>XT>?nMlmm^v>SK}Ld|4HM=Sqv5+Kgkk;3h;{H0M_Any~z7l*}pzW7IoTqH0My3$6ZijZR!P"
    "V{L`O^vt)e@I$fWwvS++qZQ{y7c?)TIuNOsf+O<r+z3ZQ7C>ZsKyTga)PFdIC8~fr6Y@U__4MFH{b!%uU}^dpoQdmz`89JnN@BWM"
    "wRfc__a+y7I>SStPB&R4@=|NhBs#2?5{4$N$R+d}pDhRZ4LjtO`S8bPGv<c8J*xURDa4JWXDkVu_%c9PsxPE9t0+KZr7Hpt!~X&c"
    "F0@JRVVhd^@O0Z8)O~?QzQgMP7E9g67Hgn!oR!7N>v}M1;5;XGzcnW`AE`4EE?xLPOV22vR&bb!r{3}2xt}Abe2rKxf_t>J1e4kM"
    "%NNgN#x*V1atU`qa$4`vhkMa&jQcycuDa=UX}h)H>_PDR8@0=n<85*lNT~j*b+(zqx8IKgPusNBW|X~2^peTgAT_qERy{C~gE|Rj"
    "LfSzBQez6z*7snF+FLcbB^Qg@ynr+RJz61ZqA>#j0{K%AeuA)Zkxp-!eh>M)TeG)gtqiFf*X0YGS)(OmA!MgQ;IKwF7EA>zO{cdd"
    "?vJ_u!>#=UizAo7nkb`D30XEumK9s(WX|@nBa%;`(o>&J2Y`w@R!88(s^p9Syq0F5qO+w6k>!P?J-av`Z+~Gd)Y)Lh5w&q``G+#V"
    "Di4vc94SwujjO`VltZ`jP_P{Lf|tQ^ofwQ=-pcb>X^7OdGE2i}y^5)rq=Wnb(bPHjUcf)PG8he7NP_|Dz9^TRG9MQap5lICds&XN"
    "ZKtZnJ(vjREN&7+$`p_L9;Ua8B(W&g$px2EXbJDw#EAIY264MI5s^+b`9+Wi&>{|d?ahYj<Tuh^fwp()k>|=6Jt}p76Er@WGlRI^"
    "tDX&j*5j|B0O$^lf?;|z=!o{zbZMca^a~YM7*XZ7gUG~!J#%;_miYZr%G$g~z{yWEt&CCjM|B|Bedgg}i#7SRzj|2Sl-@T(iBe{O"
    "OaM`@6Sjx?^ajHYgIKSCIv&^--6m<){G*8I2_@%)j*qIW0`Oc$p47=D-)qkV<Ii-Akrd=Pf{8QG&N@_v2oU9L&Hs>{8#eng`*6_h"
    "UtQb{9TnUzWbd<LHZ_YQ!u>F;!EX}7DrC(iwt@k<Osi@|8keNKt;pe$^|#xeIqTs3yb4)vf*Uwxj-dAlzpCMA-yzyB-n&#wlmv(u"
    "KGW&I40U2Q46*8SZgV(cMQbw@V7<;|?ZhSIO|vF8{-R$xb+C1_r8^!MEvApP*#b!mFrbuhP7_mxRX6(JN-&xR*i6=F1JGW66&FB`"
    "xm{sG_lxB7RCP)_?(95MY}cE(G(f|kPNEzO`LKglv&rTseBAcfs`L3nr8vEkrcvK__*r>fPX>L%sI+YNQbj3!6y?!nz~vW2fE;r#"
    "mV55pOfi$Iu&u^9Wv{Nn)I9k-(fM{0x?N@i@9_8iGjo!i9-W8i7qQ-3o7v?x(Bi~gj<^1tE&lQP(`YRum0bpa1u2VW@@IRBe<T$p"
    "7To0@q_Vx^d<qGlj*e2H=SKb@SiX+LfCIzqbdXrWGmPWt=FF^}p+V?2?XXOi)zgW8nJRgO3)fa>*bg@P=SDn9jR=-HTz}!;muk;p"
    "``>R3bAB-CNyJ%laja5dC&5}%__mud-I>ZG(9c$!6@4>tf*7J7gO>Fn=L`>gsemr$cCq>ZA!#7Nuq-|S?!j7;@UX6sR!_?cX971}"
    "aZhiWYf#O=Xg%`%t9w}2$w#RwUK=Ep{vM|P)q5unm5`LKj2YD{2~mFak6S)VzuckwkDY+kh`umYDI4(nu2dF@{EZGG6>wUrktupw"
    "$^V)v7qY?B#hB<up6R5;B*>NbX-62=@BDA#s^`?|Jl0UQj<T3oB&l$OW`g_$ygPpNkuhtK<1v-t@!ZPy1)|=gU}}l#DA9?m^4ZA`"
    "<-UeWWh-E&e^K<GG-VjyfYF6CKM*Yc=n-09=&cb5K6BFOxh-GjH5A)*o{yvQV?SaQ5yWEc2?TJxDLE!;8$`M+WBkN=MEazky^D?Y"
    "$Vu9Pv~+ebYU1Cm8E(#*i<`Bc$7BhI!EAcxNhY&723><lT#R4(W;<>`x60dF2{cXDfwA1ue)_Q0rTnkuK8CFTgPmwVK^@9=h6ko>"
    "C&!xvTTWTcx~LjW-6*EnUcwmhdw}r@8Tv;W@9P2I3yjNiYO}ZyhNhp)B<JwdXcQ)6Hiu-5_#1Sd`FhBb8}gKi3gr#WyQI_<oI3z!"
    "o!S|9{|HWinXd?)bC)$_30+x9s}P&;V$ijU<QXs|vQBo*N`D4|=;rS#D<h8j<35jYqYXR7&d(8N+n|RGg;as0|69MDW(Cd-ih7HF"
    "0pXvxFKbbvKeifP3)arRCPH<N$p~2GTsv2${k5lwIN;MD+dZkYxR<#?48e_S3>9EXoMTK$vq>3181BOyBXKMXEzkZBfO3Rl;wlen"
    "LfntWi!KzjeXPup3)J{>NVoyKL`r}yzun&WXj5hLJ5to2e)4bM4DGFrReF{Ba_?AkzVQK7SqHXh<kFsP?YTG0c&_`v#rI|kA`@>j"
    "8eZA4)K||OuL|I`5DW)1Hw{L$Ro|w7-x~ZIMLBV_Y>L=8)I+}ZA#(=Z@5<u`Ro+v!XpvSy<1^#;{B__mL%8QpGycKfu3T9Xn@?69"
    "d^2wbAszT&VKqX`O2>D!2O4=lk+a+q*$eA|aR}$=<ci!8^%Rh6a5X5uXVp-z17@ANd6CZENOiZx8q=Rq`akI~tPq?>>?2RHW8D;B"
    "WOM~pSP_T0Fc4InS5-wEvzZF!_rs*D-D9!~_7^9R=7v1Wn?g8B?p{4Y`s3BIHuE(8f%l}pVuI!HOVzS_b!A1)T&68y;l=3)Vgdnk"
    "-$=klgXQq(fgfypqtJ(mg`kgD<Mhx0Z76XDoHiW#+Mj{{P`wiiOhD+1Z^M`Fekdo`MI}^5kRk4@g+&&lHry3}K+qltZ03tRxCUog"
    "3;cIat2|rQP)~g5MDQoltlYx@3Yi%ZGq$}b>V&1gWd0&(=Vd79wK2GQ7Ef5-^*zp?oneq;0C}dnHFPyGP7BCIVqy+)`%F?ql|>)#"
    "FER{`pg%q$x0S~=@50+7c)Dwy5EX;uN0t*AEwUc@<XHM>o>aY5v!C3A39?QfJc;CokTS*2xasq-jbH9J_beWx9{MR^qC=Q#XbE=S"
    "b@u&X1FMb|Z)~0oKM|>3_yGCXn*3mm?Z30=N0+}P+OCLSAys&xA7<m#B#QfIwpd}r0#zUc6R{o(-^w4&l>Zt=ZUp{o^PXu3r1{0k"
    "wq>vhCAh@yH{GLgfCH0{#3})~<*C3-nxL0I?`Lr7^x2LIMZIPQD=v2;VvFSVSs0A<@<4=Kr3(ysxahSy7`Ly?ndI~fq!-sFU9~{R"
    "^5C>$#}Ff{B~Mqgm$@Yd8BBBU)tM*umcW3zdA(7JzPn(U=uD2Q+O#`br6d4`NzFtq-))_uw^2@Cj(ka-tJE`4kY{b3(g)Gob0fSk"
    "gcPGp$}**fWKt0*&70~iMgM5_)LoQ-3XR#>A)0FkR!s=PYwArI>;NJh4ti?j*=Z(q$23d4o+0}+U?}!|qc5O#Slh+rK`XCRBq0_w"
    "$O=8G)ksYf&Vbo}Te-4?*YKf|o!jpBvsNSx;@ey;XlU}f^RxGBA-iRMrdQQjMxYUd_d=ZGLk+T6e-JB^K+2|@FN_I_WBnjE6j$QK"
    "&%#x+Y0Z%39(nzQpw^IwozP>Jk|m=SU8f^{V5Vj>JW16PcPs_WA{kf=NLFUpPr2=OPvfp7emT??BXVRe<oEUZxiP|O5_=sS&BLk@"
    "a`@3*qbWtymSN()2IW8JYRToh#Yy_1M*Wyv>Vx7baB#|YUFt-+9G_aNfXRlcNjUQlQoP&qOcNkhaqnbxP{71adJV_Ct%;K6QsE?8"
    "PrOW+epdiz?niLF*@>S(gOB{YOwfGo&c8<Flu*J>WyG1m-*zcRM2;~?3@)Zad|e2rhoYIN8DMrU&7a}Ng~I1si(2@$gl6*fQFW0{"
    "@2x!7>_BW(GdC#92S1a2juyq=F`G-aPCN3gL1V4`4+5LfDO*pJ2fJ|gXD(nV5ynGhYen?XMynZHE)U1fIkAuxbwF?kh<5Rp6<i{R"
    "xAnhU02VHl%!1p5=zNFE;#vqg7ftwYmi8DQGo8X<)}7#(l`W-m0C9djkt5>gSu%iYW2bDw>~4qh{S$xkR*PqPMU4Jt3^PY7$tBK#"
    "vg0+`@fvXd)LMfn=df~Z<L#`|bvlfkD?y~~&31EYsp~TbdJ74OOiQB4%U!rB#?ybI5a?r(xV1CpQR=yhe2obl{mekZ;FO}zZ?K|z"
    "eE%tL-_at)${_exF_y90x1MDVUz2rZ!5#%5;m}xf#aif{ZRX0}N%xr^Cl%AeL!QZp*ONWQxZM*&^;UsToW<KWl8B$XM-@t{P@d2D"
    "#ZF<XeNe@vbiAY{SRm()R><I#Bn}9Bofhj9ehL7UZK5h;n?f@j1%|F10Pzkim;2q@my&T39ZS?1c2g38Y$cBY9>c`Wa37k>i~<PC"
    "bQ!a2)p)%ogxI5FdFtn79e%Wf1-2D#d7=IECa>=%YMz;O23I&AQZxPHuGRH&Zh;h5<o~B=wGuY;zSKcFsgm!suN23^mpAF=v{tI*"
    "tj;NMZ*_FW^{)H6+zMVc#|78gvqB2Ggh#2Zk{|X&&<&1ZGwxBLciYUzq|Fe}N1XJy*&MZ4XJl18-bcO{V>i5CbXEx!5h~ipQIp>#"
    "<kHqo4zzfy$R0Lcr<*6wRnKiQ095x3WRJSzcW_cIIta%|ircGC+^Y%w<9TCU?)s7AM0v8m$$klk!F_;|&Owr|ibAHuonHq91Y0v$"
    "Oxd#p5ub(0poxw=%?j{wvjJ#8v~j`T*38T)5yvZ7pc^n#_D*3EL}`xpuX_#y4`=<$D$)L1*Na4NIDm;981E1KzSWUP-6jarG{hN`"
    "N+#U6I{PZF(xcPrykRy^hn^@Kv9sH>gxT0G3*Uwu-^XWbR;i45w^suilT+>c9My@N@RB0-xvVm{co{=xb$@@GM<D67R}5bR4XdmE"
    "G)Cq3-0Gk`tvM~8af<Hvr-?akfKi(Yjph{6o<Cd0IuQSUnOpAX_;^LJjuO@UwgD~rz>1;)9ZFE-k)Zmzr{0-GXx1qW4i&e0z9Rb}"
    "-+yWv7aok8Stdd7Q1jzWq#;C?nZEoQq?=LT!w-2{J97;IAxLn=dp4l$z3*MOR7POT2=}@y;Ug={%+~T2ZbX0*?Q@()dI#cOnUrj;"
    ">@?Pdl|tk`n~&>?N8Y-19PV~^3){Nv3TjhciT$2#@+oZRnht9E>T}1p6@|5oXYh7hjWW}e0KzU5$v(q3x{DGwEq?AAzoyB}0f;LY"
    "d3Gpikvh!PHdVqTC2e7TJc;x_WE?vzR8&&ee>s>drApsPw@=uqm<3pJG2nA^j(m{VR-y@G>>OGujCSWYGy9inpcr63I`QYEC9p9P"
    "rH=Z{h6Cn*-K~?6<`fOG+``x846U>7L)XyyfPV*xew+X}GkF8Kql8BGT)aJTQ;goXz3`ob2PE<l(8w>-n_D^dDn;^Q=Uyt<HFx1*"
    "sS&AQ44Bcq!DLO9(~674uh2G0@Hke252%KuFFkp`fj^26Fe_1ax+PkD@Lf~Qx%XhfL|x$OpkWhGRL_$Jrqk#j!-dg@X@fpoeLY+z"
    "L!==;1J}CttDr(kX2bo*yewYP7HO(6hrM@wgTzt6!(^>h&C+HbKwvT%O&Oqck%n#T3ljAvj%d{tzR0EbS=wkY4`sf&B6rGN`TylA"
    "tb_@Rj7=pWGfh585T!gYU%u#@jOcSzm%XDc&j`2NJMnZGh?L3X!oUV)HmbWsUR0#e$~?;Gn8(x=?T9;&6yGl(D#9`^Yp|?w|Lobw"
    "=6^o?s@zjfay7f#W#=Y|AinLUquFGY;LWIE_c1-{g`!idlf9rwr7hB4o53QO$WdGas}jf0e-j7F`x0IBhu!Q_ya?QYVDBx34A?xX"
    "i;qjsk-|NtWx}uB>glBAv!j$fTjtrJsd?|9=gz@7@q%7JiGLEebyjncoYK=D{1AcpBtb&!v&7p@(`0|R)gm7(4%hMH@?*g*q$h5b"
    "Va3$(pK3a4PlByjLPnI_pAyXuP`+Y+IsG0mxG<CgSgdAG_W<jR&;Bre5Gch0gqW-1t_p!|yHc8UyhaL&+%zF`F4E&#+HHDwTHFns"
    "t^n@MI;GO1<mbf8-i#ZPQ~$I{*=Zu;1Ebl#N!0R7JK;yLsO!BXrQenz3ybgk?@!G)L_~2Q!em_vGt-5f?z_L4)M@?;rCotV)*tO9"
    "2u4z}BBms=2(OdPlXuo30O9u212$PF#YP{MHqdPTgta3*@mclQ&&x5HY@neBBT&ynO%CeDL*V0fvVm{OJ$tC@2C59>B(=gegQP8g"
    "n17~H2T;~Z=G8WTwb!${-Vabr5qkR}@wHEVZ+y2K*N*N!!8EJRoMIiXg<eh_WbZky2`!l;oIT8vwi2RvO(SBWbA@C|jyxCVH^8Q9"
    "8`Sybv+vBPHH6@nS-e{>IkfR=BOR`RjjcFH{lD=SiX3BT4GVoF_yIJ?Q-n&%JW>f!*>F%xA8i%Tg6LnU3M_39jN)#0*+ZB<N)lE3"
    "5h0RTk&o7Mq4|sl2SD6C550sgxTc9=Y?DPBu*=dvBV*k94C`Y_2@L|AxTemjGiRYwX6xpqAH+1}6e`s30ZK;XOt1LoH1rUeXcKt!"
    "<8HDhD=4@^RPZZijRORd+!@u^$McV_u=k6HMSMyV`(^hD-S8`pB8+b|8C%BPV3U_{kR-P94a}E2BONEDd_7qV0GM{?kZA5ct@7PD"
    "#{Nt!nLi=cc{rtx>vjk<*Tra^Xf(3@!mLUJn;$#Qv;5TdTHtBlrs|gLJ4PP`4{qJnVQ+Io!G38x#s#pEamU{?yk0_8VJ<k3ni~&D"
    "jl;#~SMnrH{S+vGoRHiK_SO4FApoIUGqn=DFp)w0t0<nKbScnAAYHayi*T2u00v`@x8J+nw$_dh(PUR0Dy~+bbyURdH+3I1Lp+}Q"
    "%ponPB;6D(=;I<d1=$da020w*`0xiczRTYde}9vZNYcMd(nnh*op`1rc~bu2r@}`ER!9V(E}N@ZpE0J{rvp}$Qk*{t8U)q46Du)$"
    "^$6gO>_{((PBIy;klDcPMpi=iZyZQT<-Nb64Q@0&ha)X3j%^)Z{f|7Z5#t=C9A&~9N;boA?<QyK-1b?mT&2)joxUfS$olf9qo{8N"
    "&5{e(avyG_WT0B!RD(@Y$L35{%1hazS_8V2LyI6wT)bLGn<iw@k0F`<SIbAs;1Up(?7EpFNn5SNCs4eNE2SzO!@aHK{X~ye!`p7q"
    "sC|F7)i8WNC%CUcLo)IB;=k5heC@k2jh=(0E=%0qw@K4+j>JA(36rt}gpvrYYb0SsZC~og(>%DTo`|HAn&yHh+zYC~th?~F0xqo-"
    "N%ku0m5K<+Bm8!8XqIC-ZXdGf@Nh`Gvf?v-gYo~^=@?Ru2sf_*UInQC_jn{TMFzi<_77@em!y|Ba{nkZB}ZmjA6pFiMj)iNCQ5Fa"
    "ak3pBFvl%7oPj(jBk^IoqQoOmN{_V_?fZSJvB$KBIeG^qLlnerF)P9qQw%cavi)UMvpq^vF7Y6-;f1*;fH&Zg+4fLzvE=I1BtwOd"
    "xz<Azvo@rIJUx$0z8HgQN>X28Ae0qy+XTtG!yCtx?-vaTEclN>KW-o-5IfM9c)$;_J#s=AK$B58nJ=`=$w*GMddS|jr>r60nk$15"
    "e`XSH@jT_1h{m`q?7pRCf(LeL9o%ZiVhKf3lfcp22{g}vxpIR3dT@Vmnyw6R12wSLVVZ**GKgNqR29kGCbd1k&D>PGHCXLqL54qz"
    "J8SASWUG@?6g;M>h1r}8Cs4BjC{!UQV~w?TRi?&yKq^=BT$)HE6k^{{UrIayt8%X=&0|gFC8HYh?i`Be!|RM?mmVij)z<b2q(zEk"
    ";D~_Jg4E(4#g2DS!xwS{BhmiqYNV>H<XJ2a1^K0c!kH(XMp2tMg>_%*3ik_3qB{BwH*PU2+kO-Tya#L5GVB_3PJdAYf1LJvUosMa"
    "9)NA$+2_ro{J+YVyY$NTQX|(}50tP@#pq<ySQy7%_Avt5ap03xlQYhpodu%|g%VQoV~)UrK(a$WwXBRTCeREJ2=0X@&7mj%1%)=s"
    "XR*zE1rkHM-y!e=a1E094=NaBw2O+VD*cxADK&U+loF&UDeA(dt&ToJFfMC;I@@i4Xr5qe?lS`WhvS_Lj0jT)&sZr(A|WVt?EynE"
    "6pf)*)o?6qVUD~yzjJ|?u&HmzImKd+9=;@}E=j6WGwknD0)Prp2gYVoLkMlIw7Lz@tVAUjE@!v^oL3ZJ#CSUy`FTPEgQEgph;ItT"
    "TtAXe<Hyd$p|aX+()@v_A<m1I7M%)9W<SrZjdko6cJ_!3-aKA&<<VKp(d6XQS*>d>?#p3Mvo#zPltmvTGLBqQJPC#{CB4yARq<E%"
    "x{cudQDE&T{(jvDUas$bPf{y~{ok-~lD!h47A%&?nR#n1x#QcS!^6_M=oN^&&4s@pl5JWaAC&z`z@$tVPpy|`(c7Z9CC5zptZHji"
    ">zk=!q{fkSY&02y0m*?+eZw45Rh!9umkWqn8|X<rj@>AdFVbaa8^OU||I;?;vbFsEs0c;gKqshFOz|Fqh2BxR5aS@*BW^%Y9=4I("
    "{5iiJiQ;z0-vTZsDQ(Avfyg=hWp1{L0+7PYct!cFSYpnG`gpNmtQr2d;A6$WLd+%IRHzZSp4h!Iz*ts<E(-uE-N6MlWlwL)tu5!C"
    "SOZ=Bw<ne}Ukn6;4s9_|B5c<$S?%%l41j(H0hCDu2Pi@=hU|joE8N3+rOA2tD4J!{4)DII8qO`WX!h`pq6yY8;)ROE@*b%0`!M9u"
    "&3iaBonf9O+u7Mlwdm1QP$DzQki72E$o4bovBc&hZRHnxS<f}W7di3)3mdZ_rV#daK2z6&%v8y_tb2yaWTukF7};l8pla!iX&-VG"
    "Xcq8`@Z;x@Z5bqe;J3*r4EXQWT`5?NN;Hwb#-{J_p--tBxsn5E1F^5Y01xtXm)#WLB=~=XYKH_Jg7Ut}M0L@&Z2hjoO#27{DEq*^"
    "yuv|Scxw};b`a}U`&ROHP=?-k`s5m^7HxMbuq+YaS0>)ptPss;H2ob+CA}~gFaTl^rjT7pLup>OeDF?Vb-ngRV~L^eCH&DXHV@70"
    "r$R>)Sky9+H?#I->&6`P&y{S*^Rb|z5d(HB>y0GJOE|u}cZGNia4YS)#t1wS#?OG4C=d1ZdOEe;I?4I^I$#_s+S4f(qa65q^Wjv!"
    "TUlSaG(6u^onEIO;>2-k!%B+K$G$D{VhtJlXw#yneSZ{*oG=A!Kz>KI>*5v125}{3L-W`_Syw1bq%Ooh*R%-&d=p9kz)0YUr3E3s"
    "X={fUoZ1G^5=@xn*-AwOG@yYh1R9==*J?(lg>%lOOKIsw^;LZgHtAWdDS!uP(S0hts<7=?kN1cngYi2&6Kbs+I5(!jR#~J0<U}ps"
    "Y3|xfI*dEMrCKk5At%}PJEad=|FF~J&>5fKQk%gQx36aNDvPA-9fL?2($BSXkXXfdJqiAl+n1Hlv<>GuK6cxpe5dH5|Dwcjk3PM#"
    "`2-AnZV=K&&WLPsS=gh(S(ttN17|LifO&KrwgV$cib<tib6AadsRuWpE1L?|Ky+=v#5p(jkMQuHStKUH5dyRO$GW+<U1h1~gMGG~"
    "317KhZ`&wZYb(Ln;aQQHqwEzAy;OEoaxpRAopYJ>w2#hldfQ^6stnx3Whh2R%%uQfNXIm$*UKa)Cb5q@wpEqAG6&x#=;=90chPV@"
    "qBQP{%griXDK(#Xu#WSWZZ9a}8xwgee=XBi^}KQC+_WiygbcH_`j`o7WO!l!E!M4R9h!S3ah60lP{(H^MhTCZb35SU#;Z(_TEY|E"
    "=<QOt2TYBxdy!a?N|4a55Vo?B;;dqMR!YN$g~)%?^Gt>EvyV541LME9;OyXa*NGYMTOtyCR#Fi<nK@`oJ&Xh-3ZZzUV6ozC1j2`P"
    "_-&+M@^_C-$6*uzm0=c0vsO|riBX6gB3<`?u;?*s{}_@V3xGQEi?c>{D)kd%V9p&caZc85E58iAD&$y3)>hJ<J~vUD&pqf##hK8g"
    ")7*5;FJQU`P3W)(p1zwA&b<@*8XQU-Rqzlkn%7*}xfMSR?QvCVJ%9RXMB9P`DuI*yrC+;=xRE*NP{E!#mGb4`=8`yTZ?Q<iT{lK#"
    "bYLsU!a&nb;C9M+ekuvA&RKBaJ=y@&@}~lcF3QP4j<`VTx~JJJq&gpPfzUuKfe=-T6*}@>LVMd7`1e6s`?`92i@l%`p68ixju(F4"
    "6P(rT@pJvlyy~3T1&dV&KrJY>?eAM+im`mh?M7zk(ZNP_`eFEIm*Xa3!;ygEIm#wY(i{5Kl+Hjig;ZA*(MqLTY|Vify-N-b;aQ#j"
    "BCB3v>_u?THjgfxEr3{SYV?>QmeDs+!295<E&pPLni=>|HXtYFVug+4jlNxGvbMSGi7XH^axL$2#)`^zozsQ25aSu7JDj*Oq)H(_"
    "%vun`MoPOuN>nJ5Gnw@2avpKf(!l$#A95`tBAF^|x`zY_ixU+1(R3o~Q(YtpU+Q@(T92H}q!0H2+VCG*w|gZL#Bs(U2j>hCXYB;f"
    "3%&2*7QOa_UHf=}zfOR0sXXYIN?-#J!vn5+yB;7zZW4o!4%xd7sI6AvN74B8V1^fOxH{m!Zjh((O)gT-I;T6}%cK+X#=G|QpL#3u"
    "VM8|_XYsg%qwDJC`rcj<*U{oY-3OBllo7Ees$fbB7wGMGLEEc;j9=Wm0Qcc-sk-7ymoOD8HS>8yrjdw&bh??N;5lmdc^|Dw2nx;O"
    "1}$g$@zy-6ddur;PQtE-PyS4uZjYg|k<?Y>gDulmd}FyXa@F4|yM*Df8S2_m9yPB4e=8XvQ_3w(>2-h}CR&y)Ob>`vB~cKf$6h2~"
    "%lZ$a3eqwXuM3-zW+}ecz}FuYB*@|3-_PvtDR{-vT>%h=ztipuXKM+_I$8&K{mC~hX|%{eb1*x{{f1NnL*PJYxU24Oh?fyl?mSA<"
    "=MQs8^`ZkufEpkMtEA{ef_dAUz>Rx?Q}XE=x5h&{QNwiN2icBc6(4eA%A-tI-vPo-s!vOO%!xOXr)lsT_Ua;8;y1jfC<c4qZx`ZE"
    "KHt8|4k<;{3+RWt%#SPn_82u-q^c7ayZ(0d6YF|`1G!am%Mtp~dpa^)lVEI#e-i6i9v)dO#g%r89blsjm;;D6u}q1mx@<PasIMf6"
    "M(6qob6T6tOLmD3o;5E*3M71Ufd)mWryKL=9Qev<ZYJRM;K$6~$M`6ciIrj!m=|&r_@sMV<orTTcy?}IMUo}|k>eA!udt{qmylRz"
    "fnL;b1yEw$ETll_>VC+zBzn001$W=AJ<#zv>JeSy#cK6r8}kvu01m3^jW3!NZQe@lqumb#LOU9T58UeH>*$QhawG8DK7Vf6H4s%!"
    "s{VL+I51pIWLzOtjBH)yR#!KzD6g%-ng+4gs__<uH-=~JmzkaZ(iP5dqX^5Fclfg}8yywHbvMe?lW8ssJr=e_R4Pe8>=?ksDg)Ut"
    "PY)rK&=#X0HB(e<Wmt*s3su0}=!GelxdCH<*}SOe?SLz)^cVy!2Qr4^=;Po@RwnJ%Cn9Yk`Ul@`LXHi?18<=2Eqy-x6DI1;^03To"
    "tJxn>uR4!cb+>hqUXc9TgItMP%Mj`XU#@o29=CP$GS9(BB^p^SJbQ){f3Iuj*@j=h%_dbUTe`eZnv5e3mm7+PQTuLJ@fc!APT)*q"
    "&nOnE8APX+KIxEs!QI2E+GHP!<{5-dereZ+L*?z<`?W%!N6^7Ozh+Jlyw1AnOYbe}eB{SX;KjdluXy|Pltg~Mw$ePVxemP`scxWh"
    "KcPH98c($eWhXwQ<QXEhQ|8&qwy1>*&28Z*;>_T!GHbQ}!1?e!eCP`?ZW}?#RbMd~A?hqO*{y``SS*j_0gEp?2UuG345K>{W^AGF"
    "&hPlqUE1Ca_lu>NYQ9p$(S6E*oCleYhiEY^PMgQp!}7t*+s6H~a{U1Uk`k-H+ag>g+emyXCuc@@ECY<8rCL|T8(A3DQY;L#yV-?`"
    "ZfY0!AN%b8G};l->e_>S#MVA9yU4wzW(;dJ!*B{T|1jwmza4#OdF6?rz$QY*7C-d5I~gC7P3-1Uj)WE5zb+Jve$sin0XPoOr`{O?"
    "vVI@?7P;t)pcy~H;@O@M76~Z!@Jbey^8JnoL`zUKrk*lSg-$F}%2Uh8;(X)6nOA(+lpBVlOz&L^iUF}v5X!1tmKD;R?dL1HFYd|z"
    ";pNy{Hb@mYq>b(zSG_(7^sn{nsY+HfxN08ew2yWsPwWCd%X|!Gh18_$VUnQcNs^_fgy*oSBuwhQZ%Aqe#jHQ9Qd;pSrs7Us%Q6IL"
    "U6z_jYQRD{m=@UfhZpv8TS9Sd6riXoK2mD`^s*xec_=LnKi_)%o8N=3P%5YU>wP>@zz|4}b=SvF6dIeOa$Am))_F72(2*FEo~@|j"
    "=yhNFPj1M&)HUK-y2;pTQdbe>Suz_jxf4IGj!_p{BhjYAivX&+&4lqBr3x?w`Wa56%c5!+`swjYA1{vvnfVc(Gf{fhrK$r}boBTG"
    "oAUn(`B$kmjv#Vw5TKth;iM=d#+mz-dVP#oY?vvI&R`rWEK9Kz5$<Qe>5~9c9H}^YsA$V6I?uKxS>H(PKqEB$Q>JuC74{jH#ji8F"
    ";~mcHrTr<Vl_-UGOgRD8p)#<S{lL8=IBl4fXK@URvmlP{)p3nB8^gxQklMSgs70)AfN;-v^j}~^j@+>{B*~G6B=sH-5K$`(a>=XU"
    "TMT0>NWfOw^aMkrEZ4^(fFXjiSQ7T+90#@P{RD#(IL++w!~IH~#E-q1if%FTI$cIZ#^q6hKd)8bv8nvx7HYe1I<fMtYC%g7H)DXp"
    "Df*rKwVsEv9=PR<WhV9MMq#}zb4YNmh9GbYx+44y2t~S#o$u^-Ft>I+CD5fl?l*G^^~s4Fm@IdPLLsafq2mC0%fDyMC8dkduI~@#"
    "7rL_f*9bdtdBm|-j7EXFg9otKLpi@Ny*am)f~*Y(i?1B40ZgN7x&YrRPN;YWT;tXJ3s{sGGqe~HHQWPrImX9QP^rKr2TkQs8L)Q$"
    "ee%76LD4^oC7tCs@dite_w%s2<yv31fQ9Wr#H8V(VjJ^Py8t>%ZThze_Wkmmk?sYUop#vwT4s;vppKC4LOLM}6y5#*s0n=TKkdh!"
    "z#qPVcM96}T1(>CgUg<fferH42OjDC5ZxzKlKMN#!@PR?3PzOHnRVk!n6Od$p56u;1nqWo&(W@^Jc$KE>z++CmaK%#_rFs)H&zr5"
    "Qe~Tl7@;scWIBcGrl$_y644^_104kWf8p{dBLxZbVJkkr!||6GlmS+qb3!$IamtuZJubt<@;@uI+oN|KdL)cVNU_p9Jqh{%I)rWr"
    "gwLKqt0gQ*ey|cbIvbI5>f8LkH5bVjNt(|u))vso-LmaA8Ve0(ulZrLNSEDcr#-)ew=QG#<AcR#`=QhKNZW2(_QE+b-Bo;y1@f>-"
    "uIW%<g$4r)oDwYK<qH>pKHnAAH!tT6sFqkuRZrcBQje_OHgH)kCySy+P*5Y0Wiw_QJ?_@rca3VU4Fj@<>8^((g#49y_m7_ojf3XW"
    "=7i!Gq>`)w=x5Hv;ACG9RH_2R?KZrdS(ZqsDU>%pE}d7~S#gP|&PR6Q;CmFseWQ@tw$^n=6t~cpFaVVL#TD5uG8ApkxAd95V<c$i"
    "hw;@9W1?}u)pPVvf13+;={kytFCjK`ox_aTOf3%jSs*9<dd*B~;__9!OKi4&TL$)jRD`dT^@(H11xTx?>MpoXHIljmtNQJSsPDS6"
    "hgmn@V>$6H;vc$VP4BMgWQ%rx+Uyjx+D;(4uIfJgi9T_(8L_vTTVO`Vu-DO*f80i2lMbqg<3q(Qe!qj)*!@#{<FQ-u(edCut=vW="
    "v!Lx24{rWhBv$E0XI>R~BvFN9YPn*qd9iG|WABPyoZ8NaRN3HbzDZg8x1ssVKBiRw55}X>^@JOkCBDa}W8ty!>PK4hxdk4&*S<?*"
    "=6d4%hvelwCrV5h_LUXnKnB0-Bm-ZVSX{qY0m`K-Ne|MPT^fgexqQU)m~S4hbyNXqYhMqIlmsbpC)+9&4H)3;OP-7ztP_0aIIkL#"
    "75be-;H5eN*(~7GdiUf#OermZs*$*Q%yfrs@n^Xro0SvPmOl+JQL$qo*y#AlRv+wOSl(7#cA~v;uejt|0r@CZ_w}O1Y#X7i#pDHI"
    "SvftSPNcYXrC+=~8hlDb<7Bn)_F<pwK^saz=Ld#=Y|6uOGvrf$U=Z<&I=HJe&3+t)n(c%y;cK1baDzZW3-A7VUvkn}8@>w0|L+sT"
    ")jBE;=_bRLWZ%(I-Op5gJ`llR_U2UCR+aRvUFIW?a3oV^d`<O9cnnuM>gMY6KCAeJ>oz)OslE<=J9}*3I~(0dj3=&(Ax(I0a^9ja"
    "b+H$1@Nn^?Mr*q<Luj5S3@f0L1Y}m>yt2U23`>IXz~ppxlmW#<t^q(LdsH|>t^Z|e-zQfo5RXInMQxW~-ON8H4B45e0tDB$&y@qn"
    "){u@n63i>3b$}bCizovYL7cw_+@~=7m_X)n45gGQc}tzXV=oM*nMD+O+|b4WUG>@0Iw`e#TB6cvB@c+WDO+s}Ju(Gq<H9h;T&rbe"
    "U`LCVEF7MT^aH#RRqe_A(p4j3N!TL`JtE9jQKqxrsSoZ>tR5}u>u+||Qv;qTOGd6-?+TOGSd)sOre^=8XbF4)Mna$h7=35`<OT|{"
    "PZq?YL8#}k3PNIg3q?_%uP?ByDvGacTf|-#q_?))eFz<?@GxEsYZG$EAX8G%aqoEZGQ6cT_ST$Vf`PTbWTZ<7U8B>yign3$y%Ro|"
    "!zVA6A1|v=2g^~}*>2N$dqbKU6#<0mv(MDqCK?Nbr`m)!pGJ}+&Mhk51NjYGi%Ic_`RO$z1263Fyu73yaQ$kK4XOBEDI96-9qN9S"
    "rT@p=kzA<6?~9kwpM{b&8I9yJbXCwq4|u<iRgJrqO8A&w@I_0f=5{g-!n7(lfdajt`z|r_g{PdWvI`Qp)Xryhp;?@=yRXM((az4X"
    "r<3=4i)7Bd_#)-zYc|pr$Yo8F$dMS6klr9rM?D^)988_fiLpRGFoMG11YC=N&3P9+?|u*;=(QEVh{{UX;Fdi7)#;#vqzM(`G_C#h"
    "8jfI1u=sGCu&by5?H-rl#wQt=48q&O=}(6MMPUNlTwi#L2IQ@e9jNOqP3spRVO~<6foGg)k06iCd#=<3zP9g9vu3)@+xt_iqTnQ_"
    "nl@LT%5I1TAalCIoagI~013U+E%UvGM){pwAmP?CM^X9tJ!o>p07;q*R_W5kVti$0JT_1_UizNdvS)SJZ3XP8nKMs|f@xW;ilzRw"
    "j3Pf~=Vi$sRp?N8`Mf9xw$V{trIg7D*4Z()?JWA$P^S09(qyxwSm}w*woT5G=7~vahh+BNeh|)EiciqXfR>Xil~|uS))+gD$(M52"
    "#apJQSG=xsh&=@aalUyMxUS9b!bk@m{04lSHhsdbvf6V8jer|FTd53H5wkL)O)eZ;mc+vqSPq@@P)s%960yL;RZ#yh0r*lszuwVb"
    "E?=U|O$`K->{BM^Thf#(370!BMSXV|e<iVC)@gNtbc8c(o9c;O@*Vj!?d%vWOOFYY_fWjOk@}%a{@e7{TF$Sed$b=FHQRYScQ|Ul"
    "0ct?KtjH`chaYOxc3}JA{-(I)^lP`!oyrMKIWP&Z4x9+MclKvGL1^T)v^OU37x#I~$$f?q-T>f5RJbZ)FqTi-lR^JzVlh&xYOe7="
    "(IPeD;%T(**>qT>)P2a|=iA&N;N{I1{@BnwdD?TM@S3kDIqyiIB2=>e9N!L3zr2R!@?R784$E$lo7dMNtl;YspxE8Qyh#K4sx;7O"
    "iqPAis5adID0tG9*s;Ztmh4YR$_hZn3R((0O{_pp!()l#4<pEhzNsiI1SL>lWsRafuCRy5#$=r3L)3Sgsr|Cp`0?(MNP^-@ZUiq+"
    "AL58+C8&L)vnG5e6+C_tOJRU`)BtpmJ^C|Mssw@g!8_FMF&pRh?-<y(-WkH^r9N?1G!UcWod1w092oF<zBK^>f`W~KSXdCSR^+R^"
    "(sYUmVXSb2*p3cU4Gv60euqc7W%_@twSD_tqEASHf%At@WHpi+aTo_e4rb5t>?HIHmNs@1CLWf7i-Kilguvt{?U4++%w=r8$y5JH"
    "rioQV36L9sh7GJW!Ngd(q$`p(;ye^g$zGl6O}TaTP2-qnH3#Y}nQ~>YuE18nKYG1Nc+pgtW`@Dwo-0gwMYsd*^`8k#?4XsWuWf5L"
    "S>ep!7S&p6Wu`*2sXMcTD;x*VnXo_MY*e{&;PL2cytiJAqwZuBp~yz3o*CzE_2$9Wf@7K#aWgW!bMjS;{|O>@i;ocMz$(lu#*Jy?"
    "f)+K_RPV|QrHU4ti6mn;_+rFzLM0K8a;@M%F@gJe7YH5EsixuLema6&{m?Ko=*<eK>zG{TI})-3|J&XcdMf_Ff^X}2RNmobe#KcA"
    "AzWd<<ZTZDt4L!(c?u<plbe@}xC>*h6dr}STidERXE=OjCPnb_rC9<;nM9tMZ3a%0vHq`QfLB4<U*Ti<Hk7}X6+q<gi1k@LUaa5V"
    "Olz(+g*eJfqDxHqp>})uIZx6BDyTE#=^Ck2tNfNUC_n48O@f~M0T+YSuU{!V@{~Bp2wf;`=CTH-f@;m=l{JREpY$mA%W&Ve^BTH>"
    "eb(!x_QKYI*2m;3&5bO_WT#?bP7o7DK8KdB9F4$t`VP(JW*hQEuCpV!a=+rmHBox#drQeJe(Vymmh|Wg+0bq?aGuD6i4%8OjV=4I"
    ";EoXo?aT*&ZAcBAkr5FNaN|ni!@WoO)3{Cn0VnoM;;b=>$k^SlwOcZ6ibd07Bk;W6l;%AU&T~-pgDkt^@%WUaidxkFy*HrGB6-{O"
    "eHkT+Ijf}Vn1y|doJ@1Uj4XO{>#?A4jo3^f1XpUR%l5&F)6+dryd5+6M9`%6n)PXisCuUEH@;l?A;om*ZojRcBH~kt@`^Hda@pqh"
    "Z+bhfSp;3iZMhTd%8oF)_c%#Uy`%R#6IomRh8j`ZH!@2j^BVyZ@q~mKwC5JFl@!h{?U2JOC%4ims?+Pu6N$?Uy;+@GU^B-RgFi>v"
    "nHSkrQhzNN6nhv(z8<?8!|k}Dt1NY_#*LEDS5!Sh#<8c^aUPN=OkMK_m@6hwap}th<I18g@MbIo3^+z-ec6P4u9bwHrXQ9<ReLiS"
    "n~{xK5dcY@RRUE7&f)t+>55eax02MDExC6C1XIKwXPh(TN;RrP_)Quo{Wth?A@v@dq<V%nD2-YCJ>XyL<`;(s0SZP$uo+3z)Pb@<"
    "P`(7<i@_4R=<tjLh?!cD(eoCyrBc#SXk*EIr4xxOBT^tz<LhObKQrjmwkt`!5<FZs38ti$>wTcUqT5$rb&IT&4y60=Y-yLtEHAue"
    "65-Qq3QeY-H(OQ-Z3b?QyEE!{Ws-85EVuUt@`vc5stR#t^!q;>_ZtZ`3AO~1U*Dv9YlwD1Gyf47O0x4C7q`y8E9m&9We&h9EmsmL"
    "a~>iz1o#i?vNZ;j_UyXYov;e&W6c>{+t{4_pi=|QZj2!Ag$OpyyuNb)@PM-hoe*e`+ZGyoI#zrAQ)|YTJ3O-9xDT=<cyWO;8r|i6"
    "CQGWf?4_eyI|PC2bAHb}eW#9!(D&tC?DIVo4=JPsOkzRUM$q{oRWkJv3S7?K)yTkN0{w}ukhFOc!)JuAKpe;Rk3UkC^kjJ1yqTXN"
    "hven*VEMIzQg6_>qg9&jg9e3nD?0rBCFMmHQcz`;?l8n<cu3?^Y?u`!Go4tAp9D07f*{yukl)B1SeKS_I_IJt?{T%$O_~1Z*pl5A"
    "@lU#0$0YtmVBJe;EZgRlR^VbD$uh+ht^~KvB$uHsGfCL=(i7{MwDAP~7i+U@wsg3t6L1Q&6<OiWIMj(x+ji)stim{Oqz#M!OZH#>"
    "&fzD3)=F+Ju>^5(BgvO&;D_u1ei(k^u;by}paXpaLh&7vPbe)0_lADqs&r~;4Hq+pMGKKN=Nt?!VPRD*I|b9;UDE}MMmtesh>nr4"
    "?)!_dno~V+^!|ESmj~_C${Nc6o@-$Q66QcoSL;v|aFqw}4t`)Bb8MulHlo4njL2_KPliOtuB1XXzR?vK(z>o1A`U0hPWAbZ8=4M~"
    "sMVr&+|vyPQ@UKbI<(<~$^9cTqbeIh6)b4ZxmVyIcI@M$?)W&NAK;c???v_JXkcs(aOVKjxZva{Nh&fQBmnvO;UBbi9F^ZG;E6M>"
    "eBG{mcd>Ke&T9b!sY~7v!ns}#Zbc^ss_o|t&e3-hCZT!@4pew#Uv7`jp#S?!LL!)5O1-O9nzo=$51KkovoLhqD-RKMz{pBLh!%@l"
    "AjnUDg6Jij(*vuTHiLY<_s+00z>-VQR_~MOFn<>Y#}kc!?;tmfven6dO5JwT1P%JtdmHaX@2TF!zaXr;#`;|`s&A;-1195i6i?w^"
    "(?iwCKWN|OFXi81zzGhp<%PPE{P}~V4c4Ih!fG7ei7^z)RrlwscvQUE8^wi{_Os@lBhsOek|+oK+W5lxAgr6D6`H^8%Q+87K;gzZ"
    "R=39K)>i-2Jsd;Z3wwnldIB#cJp#JiVb=*ld};MIdQ!^Ya+7pzeNcYTXCt#^Iy_C3=&XFdg-T&~!p)$B=Q*)=>#Lb`?<E6Lu~Uu4"
    "Zaoqe>!wjVShPW!bVp8f!t_O|*BAA@G<ifX4b}|L#i-}G<k@DK+Ax`fWBBv1sy`*hA^Zb2s8pRErkovfIdQSxYq_|-b8bsp?06fq"
    "@j7@+9QzU?Qw4zYE*0<+1Gnx4qBlRBOG>xge$-{yGER`?<b#6@xY2z+&c8Eh7$5()>BdI6!RMSUml@(7p7s0O+J(2^UzKZ{Pt+Hz"
    "&~G3)`Rs#j>9wsJezn`G$Z`C~^TwIpv)1R#dHIf&WeV{z^-#?l3KSR69}p<=KGx6v1{r0VP#1Z!A|Bu&Y?rE$AuC33Jq<9jBe2M8"
    "N}o%8Wip5@fm<o^F$`jQ@x<;<o)}>b+pON;$WN%Ndt(nTfEibg3jRUkNEKKCdvT6+Ct*IFBq({@vZ0g<*|2|wTQ8WjJ7&**-jp5b"
    "xj*5$s@1g)oJ_sWD){RP9?Izth>-M*AU?BdY5JB6;qOjm!-GS<G}uT=C4sel<7Cz+&A9r%#4#BZ#cBU8{#4F}ZyF+j>cNBR^e{H>"
    "SQ8lY9gAR%*Z62o*pd-eiYgBszrPaoEi;@!jT{YL5SZg|QTHk==Yjo(<`$#v3i{`SUql?=hWbZo0HXU+m!k-Yed=Yk{mr`LQ+<s("
    "-+w{-E+DmjkDy3UKCXR0E!&EE(E2ItUu@Y45b`~UuSHX!R^Sk<iP(PoYvu#PbbO2f4rhM9(yD=vqGKZt`#Dz3l?@{?!Cv6!R@1Px"
    "3Gmjc^jRhfj!Z15+4iKQi>y}ax<dg=`EdEv49{<=mK@W`3tu0J-gq6kx-Vu8SQpB!BC#!0DK;%_)zJbK<5@67GojbnwlNt+=S-21"
    "B2H``<Q;ihdUx9XP_(lV=0r`CN+A0vYUJ5BSdx7fJZ@_QXo<k1Wv7AoZ1h)lu#qU?|K*}l*-MUo27CP^dOJoS^P~XY^{G$?Gsn*7"
    "u(qc)@GjGmVpRduXOR<Vr?g{7Gf~}l6~l_@1rhX==Jmg5wp#8(!b)r1F&6f}040lZYut*Tf@)iza3*H>)M@{Q2qQcr5|o_b`@uLA"
    "iyLWGLB`>8n8OLjEVU_~+wQ8F^XVEsPcAiNs%pTPL^d!Vf%K*WQIbMiqAXolukO`L<p*2WVfqbW_@1tCm^`mE$+j#W9^2(GZWJ;3"
    "_dTC@K02Pxz>LCOu>*@y49R<#JF(WB@?9ivyo>PNqhcOq1S4R%=^ZVsEeFTI#C=_Uisb8?lj|O&?`UW8f|`>oEU<4(X=Y*DgBFWh"
    "GntU_^8v5W(85?vu&ss%vUk!U=O~nQy~Qe_68kg{*nOc%%YBd5+ti+4Q4i_?EiaU%8eTur(KWbfh<w!);S5#o(sdAx#U~kaQU+nt"
    "uf#n6ybPxjB_2svZ7BT07e>LZQ1i@76QfII6o|D9i+SWohg!=^4=B5g43joXW*xg~!pgH`uDrze``>FjdVzp|29zhMaUDodlH^d6"
    "Ll*pLkmgbhX-4?VhO7*YkY+NJm%s}n$GK71pvod69Y~-RC+jva?dS~{&+P{X9@vy-;Wzdmj7#M)N!!hRRBp@r7=3H6FL3H-tf^M_"
    "eR|~-IMCX*&EUi0bB<z_Ids4P5WB1+U>{rR0IJ*6%GpUa>(YClCItQJ&>5XVDzh`{ZtzYt!{!aMB`euxqc00b=y~2>Et^0`;bW21"
    "TDRisd*{Q-i9!*P#K7GXW<|Dt*g#^l`McsnUE+h{)%ysnyNKHn&BuYevRR?!xi`R9?-8^*Lek#=MTc9QPJrj_f#8YxvAwLJLAJjA"
    "feSOV94MDV{znjNdM^AU%A0YBrV#`-WlrO*)?yChMW-cCj=bS~-ULKAj`S?nLcn0zVLG?h6LFhOci2ocH^@Ky7NVASvU$9IKe*Kq"
    "zRr2#1+`({GE-8aGoJgQFM`*ij1#>ZQH5IK2|^2R1<@p6iM5uK<Q#MH;!$0AxmNdg{6)e@cazH|uc||7gIMH<rqaP2MzA#M!RJJl"
    "3K$n>M4;N1b`aBvlu+}Jn|)sN{%o7YCMPc$iBgKziUB#@?}RzLWQ#LHz=Y9-+7yDXyEJ9{o~PfHYTU}BdD8vVf2oze!I!JXM+!kO"
    "k#2c5hvqTb!>icmu`(Faa1Iyk;<c9xr^a18%jBDD$UA_p&0e@eHx?fr)kEc-62k1KyRYm<^Pn09jjt+Ekic~{m<}WDzFbcz*JG*r"
    "koP<Ax714rRoOBHzvvm7BKpw#U}#9DTm<T}p=UM50w73UwcMN|gPmku_@JFYwY;`Fgpiw$YCj;9;(7iQ`1h{OLve4sQH{-IYET;W"
    "?hxsV1zJrr;uNsw@6<2^6MlSMYq{oVmEe-e7&rw~f-uB?K+OxVBuxu;hi8KB`(g;z+k)h2j(oK9)JJr-ixJTF?`aOJW<~aiA;t8@"
    "_(a7m0^J6AB_n893v~l!d}EUbL)Lu1|61R{iIUCEzF>^-RiS&BYaz><KICK$C$z#J(=%Z?HfPK_i?MPI(Z}89zTQDY+S_N3oy>Jg"
    "Wswbue<^k!M!v|wTm$ZEHP@Sjhbmso_^JJXkz;}3c6soSBaw|DG3ytJX!bvfB^Q@XXyR}2O-1QH{kFCw-bO1bGbq+yC-y|bUUdjt"
    "Q-Xxp%PV-G<@-Ezh1`j>8gb9)2R=T%Z-C<MEQD5NXUr>PktT{<ii@}i4N6~zw~4^*BbCz}TfJynso$i1v)MEdAdP%*5-hX8r?NB7"
    "NR^>w3@gW&cOdP3#S)&?`E?Xd4(@B-G5xG9_9aXGyTOxu#wiOATg16am=*NY76K3eBXiU#aerb<WBj!Y3zBs)FpG*N9Qc}9Zu>94"
    "DyNBGNB-bQ)!I$-fLsTwST}+C8Ryy_Jr8T{G~lCa$yc*FY}H?LA^tu0t<R*rNya0E8_SE#_b%BWXzHkspfV!Ih6O4q46qbYypK8`"
    ")tqAEVVn}qU`Hc)fLB4hk`O`gcs>>&Vbo9hTVfJC71CX%O5~-qx(yG?Q>k8Rkr4&~C;r%vmWKh%bO|kg2qaCC#dGbVYKe0~^JeZ7"
    "D6V~Ps)R>lnz4{^Api7A24!ynnTno2Uu5aQEw-R{mNS5?z~;CRZ2q!#eyqs?S;Odg8|ux9x_e5s`}`avc*ueOyKxC`sGK7eD)#d`"
    "EAzn1nhPZVEak%g*~KN{O^naFsezy(<%R4ndvJ(6RMjdRK{_uSV8Yfk2(dJ26r-w1s(?35ypu(HUVcw<=rSb*|0%jX*WMI+cDnhB"
    "tDSa(H42#iKVS8=5L623#c(`B^)yV(*k%18cIA!92i6igt&AN&<aBv-Z{RCrs8)aD`5PoiK!O*8dA7BJPJR-&Hw8^|xutD?RN{rK"
    "mu=Dcw}4&*BSJ4@T7+q;avp-+Qt{y@V^<1-AUjlL$YDjXE*vg|QoqYtbhAT15skc0;D|CY7)-G9zKoO6!1~e5(8nFLj)jeT7cARx"
    "LU`0r{lYFbdP&i?$aW39cgExxnhv?MpMc#W#Z(>~_IW~*HU2g+Ta%O!ffap4o4s@7YL?2eTYI+{7l>G8^-(yhIabNah<y7D;WYZG"
    "5jj5KNIkr<Ti{Tp#p2-Q!#v4lS>lPp1fMd*&B#Y|?v6$r<CQJ0dip3B&Zf3C<`KCvtHGEM3~zQzo=@DPdcdoPv0fIfWF&sSm6g<d"
    "9c^WWnZ5Fh8Df91B3Bsa%zYtnP#dse`XPE}K6xxm*837OpmU73{mSC;o`%81<BFIlmi<I1HR{PCYbF7R9wabnN6Xx5NXtQ+I^5Kv"
    "Whm}YxF1i!Q}AhA^xRchN-LbqB`u!Yh8V|`z%fIL9>LMSEXgw+-O~>zqN2`*GJ^xjlXv_*VKDDta9<Ebfr<-eE?2{WQ*nX@)I1<E"
    "Tw66nnI7RD5jiV&XGyOUyPu(mwPIXJ`Xt4STl49}htYJaX-aifNE)Lf^zlz_&gT;JC$6^l$8|;CG!wg`)|kKPvYnWx`yK-X@A%Q4"
    "*IpF&$ec6vEd{l3Io_Zh3jdSGkgLY5C>hdXQ%y0Z`xNEftT61UE4v<B+*cXu<<dd6a;mufc--9UshJKNM4Ek$+8!s&0%#4_0ZrYS"
    "9Sz2`R@fmfT$3N>@MiBG$Lr4&DJx7#I$de^kl`wiwBf`>GCFq#t$}DRe$>*TN6V9GG3=m0mlr`X2(@e1@a8@w)~#~<)4evk3i~>?"
    "@oB`B{jNv`?D%fu>Ox<zB5YDnPCy$i*=NV2VZD8P-M)rpZkIv3s8frA-r;j&-~N@Xf;dh;h97xIuFLAR4NRf-&;&56Gz}w&WPqPa"
    "ydN!ZurI0l7wx~o7+dZhm__schdhM%UW)82(ix1>9|?hxa7AsQ1h+>rT0kZo5~OqDye9bB$FL7YJh(p4SD2Kk+5WAG2d%%TRzy?$"
    "mwh8?;H}+YBv@iK*8QfI&j6Vmp<y^HXZ_T_CAnZ05-VpV#x^@*Z&r+WNr(AyA4eC5nqKCkEkDzgKs(Uok~ICbG?%&$8!}9RELyBk"
    "+ZLPP9phk{mfr8gQvJ~mir*Z9Z-BL<swT}eN(ePK7hPod312tF^Z4!je=>93wcT(j0h6yeHLxgJCk5P;VNNJm+SEPsnDtg36$)_k"
    "Udo%Rpil|0<UU@VbF;Ti^5x}Z#h-fyXg*5H#tagi6k-D(Jy$4so6mzEeg$zvw^8STtkl%wq?hSn<e;^pfth_Uu(Yavm+JU&J6i^?"
    "*hk!$=4Zg1Dc32vDCkr$J2)owy+0<TOmFiiys7?+P`5Kc9Vx#Lk-<2O#s6~f;EhcJ;i`hqSORdU#P*wx@k-5VDzqe|W#g${G$T|O"
    "7EBSQpqe+3ARFtsj=>wk?r=5`u6vurrwau^1IQ2>!fZcWIf7Wi@`U}sW!Rgve1CeX$!?K_t&>^B=H%>ATb}N9q~nu%w5GDX6aC8>"
    "oHl5mnaMATO0KIxiH}Ya&0`%#72o_Rdan)IYg%9cbhZ%@%3{D3vr)r#tEJ6@=hn~xNgD}aZc%WJpj345Y1dcdWYZH&5|~||LNwGp"
    "y{`-eBr*41@PD0<thJ9^)N&a@Oym9MOUc0Wg%6Ot0WrCkT~LB*j8@-x82Eo7V5&UYAN^Wixern}0Om@IVH*{iDYGgU0&Np$KdT4;"
    "MLdC8fF*}yVhPGn8bs@UC@v*%FVT;LvV3*D(}p_nRAe|Y)B|+DQyHFpR|vt28iH5`0x5dSXdsO+sRcC-o(CFq`icRg%l3oK-QqW_"
    ";e}x76*>$BS{InU*9qJw4L?{c4o#cn=~y(0#3TGfJW(P%;?=u<ni4ymlC$KZrdIDfI7sy!eAA6eFjVQo49X^M6ccSB9I2yyzzW{P"
    "u;wmV4mn0P9Ov@6H1ksZeS9q!%-SZu)wmS?yR#Jsz@PD@lvS~a_secMy6zc3a+7bvxdiy#%^wA=b&6eLtYMN5nn5<|7>kgWE0Lj="
    "TGdCNxv)84h=jV16Bo8_bAKE5wZY*pqLcDO<ncT`kk48^??WftQ+|>gMcUD#o>%|lB>4i3Ac=i$L%%oH^i@yu3R=!0Jl%A1ob9J{"
    "x*7@bQu(_aLcu7duzs)m<jCBw$}soM6I?mmS^t%Y{`5WNJVq$+5ca1&T`jH^J)u*%x0l75J#m>x^3Zs`|B*6pY=-m1gLKJlvAs#?"
    "TulJGi8a#pG+=;!!Q++qZDRls;mf$lYl0J$L%64ZbddOAJAJGHOCn`o+pT<5f6ALlLzF$N#mJJW`{7F#DYmd5f!v8tSd`6jCS6(_"
    "z5G)_J2sJ^Y1iLynC>LQ_N?YpJVhif{m&5D8W+>}xcPQZdtusrppmvGuo+19JKpu&%177a^6y+tU5PV3Cnr-EMRA2L-BdQw$)nd+"
    "3yt(G(R;ha`h~azxo<b|m6uij-WYB9T{_PY9~uB*CI`CZ<iBgHXO(AQ+=-d7BfthdYR<H!)NFDLG3iug-4|3^5q2ZOWsHB-BMA>c"
    "(C^%(MHYf4K^b#WT7e&`mhIrM3c|U0e2U*1Kji%ZvU<ltVtvcSSDt0kW33uXWLIF{^y{!>rKLMEnMrKWGY}%LOEn~`DMBp#Y)6Xy"
    ";gX}#2md+LIABH@=>p+7Y4R(nKB@@__?h2!b;sk1AF#D|?UEML-Xk6G6CwGo@}%h?&ts#zqUuglJ%<Prn)+k)NBr)^36PNFEyf+C"
    "2Ut$7)tU#0b6v?Hg0rIGvWLw_j|KwCrUT)bP80)~N}%?!fP3r`H*(`L^E{TGE>di)fj-YjUrJ1V2r$(rq&loBW#$oZehM(=hqmX`"
    "*i^mSg7xhRjjU6He`~>EY4GPdDufj=KDVJv9Z#CE-iefqJ@g?cl9F!TwOlG5KF|r&HM{nplpJ2mBe3TD@%q~!5~BF|#1241Ja<G2"
    "BAv5iXB|4c*>bO~?Q+Vmb5x*n#ePf#nQjuT0yx3cz{D9l5sk0Ral8hrNs%GsQZRtQeThUVyP$nr2!zmzF;lf8gg>bT5ZIsEhiyg$"
    "`I1YA$ggguO7k{s5KK6ORUEMxlKGCX7%Pob<<3Gr+i$dfdSdXDQ-Mg+J))*%+$lVk{0m@h8J0AcxPlg``!9S8l=VR-J(vYb1UYEZ"
    ">>ROCB_gZb(vm7B^>P2remOeRc0LfF2rUk#m@V$&!5cP!T7A=&<xx8MS0*($K@+p($ynPFPv$ft5K`xMu5?wbyopp5Q<typ_t>^+"
    ">sLYH1@Z9A?9rVy-HLA_6a~22N0h~q3uc4SwUbi^1iMNomM3ya@P3#wA_ZNRo?hG<@s=g=LYF+U6n~~9b!d{{d*lDHy40s6r@&ga"
    "2Am1Ywya-wm`eRiw9Jht%?Ky8V7Oh=d6Jf`XzBQauxWl=XhOj`dvOx4?i<n%hv^1*t+{=KII}p@PLllqeoy&Q2``KfsCbkKrbe%-"
    "LDg2$@w>(Cq;&u-H<P2cZ#_clxvq(j!s8A~#cW@;0w?q)j7k3kz{=V5pxcDlR$x7kYteWjnU^!0>}eLv3cevFt+p@F44k@+`%S9>"
    "I!+M%vL77E2}Uj$3RL;%twG75{<vzRdvd8`p!c4=(4E3&a$mG_5*a1vKpKEe*;-!AE+5rM!XJ5^9ug@HUo(-ccj6<(MmPX!R=Gj%"
    "r;lA*!p8qLB(JK0ga}1;T~2wNO&4b}!lE^?sHXbNX@~3oZ*Zirc(syNN}~v8GR1|$l0XF#I0?_}X3Fun4=i#2)gLDyr7qBCc~|37"
    "Y6@>$0K(9qdBWe+ep^}0SEi>pLQ8@THKc5~60D(2@E+-sPSN@ePJuVEAqo<xk?+}LY#I?Fs6Q`kr<Jwu68nW38UBNQ%g9F1{sphj"
    "=DoSIquI*u)Rb+67L?ta$ETF)lhUaCYe3=MvTCfc;S@{n9HCmt{(?=TEYnIiBCQv!THc;*i=NS(So{$laKFu(VO7_Nv)mxWG=ALM"
    "3;67vrn85$Q|gIIUw`~)vEGHgzIJ~J=t!hU$N(+`1k3by2?3RHWfdD@TR!3#cP(HFS9?i7T4Tfr13y;M=vA*e4hWH8!?F~U=y~#u"
    "w~9-06PQjrf|I^yoyniQ5Gi!{YFw<rF=MY8Ex}^VRG+lu2IQ5)6e*6{K08~P=nttDv+~N1t}oE?gGr6ERb2BG^CBX~AKH=*o%D`("
    "*>`aWyPo18U;XIO>=O4U3xB~a9<u&4P0cxmSjG#>13(#ZN#Y%V*wc(?uqISIBy-^h2L0TVhZrJj!r=g!zK%%p=qV21p9b5!ru)9D"
    "7J|t`x!}AV2IA~ioqPY}w*3pzaI6+e8`Bnb$<oDx(C^XG;9Z9PzJV#<6&(4k`DYLP(p3}a_4SEQu(dv(r$7N%pm6^6kk2Qqc!qTd"
    "v+^%0n=(u_qQNtW5plTHZP*WE7Wboh5FYwU6jEk)DY!1;>2PqJzyPlzu%f)Kr4hMIo9)T_zuWUzbzxru8NdI4n{-H)DogUi0Luc!"
    "R9BNu#C+mmejDk~@Lks9x`dewYgxJys0Hg{gd3hL!KBySR6y|K9sCIE|0d7Y^2z>@0NSp+=A<K^sN5KwUn3Nq%^_M)VemsoyRSC>"
    "gkaMCIEO4c(6Cu@?F#x=7b-YS(+8Y1fZEyiXV?}MIaisR{-tc<<!>RU?lv`8A7|L&)H6|JxU?$fGSIjMbPJa`iu&FL_#7FH0!mGt"
    "ruR|Sis@8hRi}x!K}VFSVOl5VZ6&{qt<qQHqXk(>KWPMq_!tL58V-7&xsS#t3j9>Xy*T=DvBwZE3!ZZAk2Wob;&i?Gtorx(;Gr_7"
    "r)4*=om>hZ14(t5W&`R|Q%ivSS!Bk}iUL;l=i3cos$QobhhFgTYR1mJUVZ5OtmM!QnZ~E~Du@){A#!|VK|(mV>Xj8~Aptc~%Ltbd"
    "Q&%Xl3e3az*Hs>yZ^qSI7Et!b{d<C~JDpGjLal8b<<6AJF{vo}F^|Va+3TOvi&9z1KpC0FMOC;7yW%WX3k;O^fl*G+qI&MREta&V"
    "MijFe2wb)vJz2C7qa2YzI)0Djdt7ZZwkucuXktBQxFqr$EgNs3F%Gs9xzGJcix|q-Tx*olQ<Fu=${MlgBj^J?n!-W+1q_eEl5lS8"
    "tq8MT;u5uR&zX#f>ZSmm#IqB>r4zb;9brnG_lK;mE+YY+ghrC+{(x!-mP22%J~C<<9Zl$%r7vo@6`XCKayID7cSASnK(tf+)x6nV"
    "f5wlSBZJKJdVVHmqcDw*PMXK8iQ3%-dQ^3+;!#5u1XK#o6XqQxMC9-6N-7DSql&*di;yx988!0s1C#*iN}&dUGMF793!uG#Zh)Yp"
    "tpS!cCLycSs};JXOpB&ZFo7Xf-C(f5A;t6D?UPMk#kL@9n&qun!$tMnvn_O45mp4j-okvy<^pHlZgP_-O#Wp8>ns1)+=3!RcFE)4"
    "3!CY*+4)^B4&?X!F~`dNh392m&2)s>*<=5k%F?CKYhjm~*2S`z?Lw<aPFo}}mR=gg22XQBuaI0Ho^xVq$dkV|1&1^d=I0CGO~rA|"
    "#9d<Emp-lM#3No%B57HY6JKROfCW@<aOKUruAra%<kox2yA|^OP(4+lwQm}iim9tk@r{+40w`J`Jzy)chX`zCyMG-k`!dG;Y?N*="
    "6`Q+4$bgyBw@fEBl?ssV1s|t)jwg6&)frw9E^|8_*(N+JJu4so#8o=k;|>o29t%*Bnz$c4n#pB?*?bD~A*-zC_aqn)b@mb#b}3Bw"
    "&yi1Swc{3JVR#MEd(8wFPjj-7N3-u-LbAp{d8V>EH8+Ovzm`iU4v6`zG_|~m!zaQ7hDn`BAzdaK3v_fKDFtZRJ3?F=Sr7<4$?hke"
    "j+-&=D4U#oBQj{Y_^e~8Pxb5baM`Vk+S6?C8+oT(aV7*8+4lHC5AOs*?77vSlr6wLw43{yjNAUzfQ`2QoAR;)#=xzSit4FO!wZuD"
    "7T~{sZ!SihY+1SVWi&aI%PCQpPIxLhV;IIHouxnS^iZr55Z!UxRV0?M=KncW*wj*CDZZgau4Mz`FU`QVXicN&5x21ohc6qC1Rcez"
    "l4lm^G{_$HIIHCpFNwa2yWkg7Z_(5BtnCqn;9&3#gNgp2dw$mFH?efotz7u|(3D7dTG;o!qLkBPt;M(u>eZe7wbKpXao18Ndke>_"
    "dutj=HKYImq0nG60V<{r5oDdgZs_YI|C-_>`i>|gOIctEKSq!9W9Koh8zxS^@}%3&P&kEu5|PTAV8#GgC8Ow?kQxQf)4;OmfP*m<"
    "F!Q=A$$6j`M3cf*q&j5B<22X+!d%XD>fdq;4xaUPlvG334oy<-=7vr5pl4uJW_@?J=*lbl`51=Vl_S5>EjH1KXS;%f#1c8JVYKGa"
    "F`#xCW)PacEe^qluL5WX_V+&p_)KS@c9`7Ec<*eL9QU4kdOKe=Q@bZLY=mi2#_SJBFXFcVrKv-mO}z`PhYTGI?b_~qtj3wTcdIsR"
    "wDQKj22A<8GVh=?zNJ#~!!>d9?4(A!XGkl(&{CJX9~OExR3nq9^)poe7p5`zlg4toVERNE=8={mZ@uiyyS08Ga&w@}pECZOh2^VL"
    "Rc~;!!QggRV<kJda;VerDQitwM2V~T^+k&phCMgiP{ApYAF9o8#6uH#kL@_(P5Wk76wVNnM2AE%19!zy5!o#^e8FB@^AmT<n48Br"
    "UYtuidtv2MtfR5MJuTM{o09Gk+$tj0eHwbf0*w>Yz!{N|c${r-0!9+RfX9;F&^JR29Mc4t{96+Qv@~KaJ)H3m=+^Lb{V0lDhm2qr"
    "q=$k<|JWGHH}PkgXK;a@`|X58p(%yox@8Spm-jH5dY~zk@*QWn*%|bmaxhD0qpLKm^w3${?)t<yLN*zde+bgJKCUeI=nXz8gO3HV"
    "0;1_EQwU}r%zL+1ARx^k&dmp|I7i-1aDbFNnpR$pk#PnSbGUyW+W&CTh<03r2smQXNUsbdLX6KcHI)6zFzWsbF9sv*s$h15Lp=xR"
    "cq*_Lm%vW}fVL0xf7be#y?vm~IT*MREw65ECvtw`3CJC1#WWVxSLl=$QtRkF9dms)htMp$z*fR<(QL(vNr%XQ)u<MUNiXwtYzBJZ"
    "L(Jf%XC`GmMpGo&|78vcQ3gd-9{W!y-_5~S;SAIG)B>0B_qE@Gc#sS?RQ`e+@B9&#@9oj;w#^k*R(FU*FWgqL958exn1gWBUZ8#?"
    "16=cDFOxshx2qCY3B`vqx{aN4E>^7Q`o!oDzt=xcW<uL0S)li6fo%21`+?ZToQ}IwrQiENaU|6aD<8E}8s|y~ftQ#144L)(ARy2N"
    "NuW%!Zq9Ev(~2m%fw-PBerOi|0@{K=s#{3-4W>oxOTPBi{Mo>kALdl3zG{(WOdZ(BhHT71;k9<9cN11{x8NQyvd%mLP0c7`8CIV|"
    "MD4)#5T%$#(cBiRUkBCi71Qi4>_}K_T~#?BN03X}XG^e>jGJvSx?P1rH=$@spQX;meLJPy8=Sau6mI&`d@;>D98acPL4xLG;rXK4"
    "#4LS!e}2s^#?M03fj9K^u&6w{(ITgbAB9RR&~0XugWiqH)_2k5%zqqxU*sD_%!wX-SsCM+qf4f&hB*B@YP0oiOH!Fe&)#A~)T%^4"
    "pPWd59TNLFn!i6@ZlO5I^k<HV$N+{s;B>?*BD?=?;~l_Eg{5Aff7hjh^X=YEw%|d%S4r#au)cU9d)UQOwfmU=M|;Ay9vX=pK8JV_"
    "znGH>g1X&jh?P^z6+$6@xsF}if{(?g@8P0cxwI~c=7Bv|=$T9#E6L6quS=5huAj%`JWFU(-pq*3Aj&(<o-^_}w9F2Wuq~ioJ;df;"
    "cdHuaaWJ`B;j#qX_g7=oOj=n<?XAxea%B_A7*xo@$jwi3<v{7YJXsA)cRyMfK^A?PSPrSYmmjd~pDS+ZAcM5Jt#H!~Z^gF%iX&G?"
    "gsdaLMHNq{@io)W4AVQ?K3w#??@($p$c{NWSCg6_eHz76yiGC0HKc2Lw<P~!#31>@J<L<yCQ!>uW()3SRr^!|)rIvkXqk!fQfM&<"
    "RnkEk5(0)fkf=DIf_N|%+18NVtmO>pnZKW`qmEkQ7iBkM(!g?f_Q*sVkN0gXKs^;xS9lslaNxBg52re!FeNS42-e>vCtQCc^N_T&"
    "Adu!GyU6XWd3l6VIQAeYym@1+eK`VH=RQr`iA)>rI-4$&KvD0M4s)nhq2+U*%uEcO;UheS+Lv)y2D1g){N`JDII2S40LhTb93uu_"
    "N(Jd^B{VXJKZ7l1Mr-a}=1qK4Yds9$nFW>AGGCYvUr^|m>bqfEYCUnUeQEd0kzi~kRUA5Ho$`&(a(9^w&=UJnm_N_itZY;LK>%nY"
    ")pFxDW`mF>{7IQ53k?A+{eqV<)rrZwP^94u#C}mTSZV>yyrdk!kfI!D=&3B9xpH^)7V)8nbjCdw`RlIe|7jEA1`igzlay;=)$KY?"
    "9KB_(%2kGHAg-IgwIp0nZNMU%H|CNqjFyrVr^S2_Hh|XqE4pjJ$tJ!Hey?|V^KKy{csb={fvT|v#YJMTy~waIHOeMQI*ra|958W<"
    "8+R9$O%5)3-)CIHn3dJu>#6bi!-}a!{5UFZESWti@>ur|em!y28kTi;v#j>|T8(CmKb3$?ImUPT<HI8-jb69B=e)HwnIisc9hn+?"
    "CsY|#A-QdckU`S>x2<xx<qn|>l&0Hue~K%EsYx6S8$huh?sGK*U>=7SCz`N&bDe5&SRGKV{EN#q4V-)qY2l1$KXu1D%q+2!tEFmG"
    "v5K@cTs%YJ8J{0`1B5%Oz*e!UoUgn%E(H{gz6!F&Xu)Np{^7ngFOls7l4M<j6lFp(TBprqpBCn3+`s<spUA{U`dFo@#X=!52UYuP"
    "9dkV59YWJ8Z=QB7L@IS?v|@Uk{LiAv=QMYg-;<u^KyK!locW9Twivp8CceoEz;z&`q7pQ!%+F{n6Rf0rI()@<6WZ-ZClwT3)c*&N"
    "y1XU;lEnLF&yc}3HNZ!M{tW1CcRro(tJ96Bwm4Jtl(D?l0AncF)dNb447iixy@4?khOV3?+PD)VhlV6}FCjzZ!0BLeA*p%3;j@Du"
    "L51*Y2#Dnd_GcuDcW|6RL**I<5aaLfnA=XIpv?>#i@qDU_SBgeO1U<6k%2E2KdogFTO;9_I(`ySh&?J^`uHaxYsR;18m4jEJpw#C"
    "bP+d%{PblC>g4y|MelW#xpwwja`K_5aNP4V{NSV?W4TCFXdFUCkG6UGnk?ztmA0nYLY6#LxhAW?(4fpAJgyE3ZW=Y}pZE#J#(64G"
    "G|7UfOwZng$`XpuwXf)*UuHKMLGH-#_&w#rvwoaabdLoiUrdDcpVq>Rn;VswM%sHf!`qV{7Fd|I#voQ^?z>g&E``bu`4l|DSPdo;"
    "E-LOY3xlk}s8mjWsQ`KDl2s##(2C>Kv<nj@Q$fg88jn{qz&Af2h?pe}BQjqAM%cjjy*(NFTEAqDi(>L{Md!+Bh=+g289@ooJJ@eQ"
    "Sa?q94weoR{;Xls0NYkL#JutaS|!wuv6=6n{MbB`uJ)I&47b1rN@8E+nb1fbwS5vJ3Qt5crGn_8afrOhL$>jyjZUcS|6XD~@EO=}"
    "P>`g7yVkfN`wB^cdjYl_eXY&n5ex`@$LdlN{;Yn!mUu|0RbjLsds@#;dyQ8$TESRS^VqL5`{tn192OyC@*0!_2=5QBdC}SnuT87)"
    "F$7C71Y?z20>u>Y7S2oHD<FCVXV(@YrNT_*qpT99wEd;+^V-@Le`z#S6?UF);Qs-ZePGEB8>lX(nKswd6+f%>N(BaW!el!Qhz)}>"
    "vz>SMIL+nAR{gm16W1|858G@~U&L)htYJSd**=iXrY*Px0DA%JE<!!<&r~Eq#|cvY9EJX|<uUv4Dw>G-AP>M$xYm4Je4GOusg(j>"
    "&sW$1Sp*V@PVoA{xr%s_1UR9%@H9Cfm#W|^fPh21Sq=<(-)QGOgR=C7>+Y{zj%mpcSVoMvs(upxwU0zJ%mX)=!$^d2G2mb@z=t#6"
    "QgFiyY>YBem_hfh4*OS$q|<1<PVq$bZf-=g%?f)1EtTrZXc(|Y=}__VKE#ie7u-YWX)W1H#j?_`NLVm;{M^&wa=uNi@A$ZZU$tM@"
    "4&+qI6AbLZzS8guVxaQXi=qUz#8jY(j8SJvbE49|`7e>}7Ies=9jHvk@vO|~dj*wM8#Q)~!hCD8);wxvIqT$#{3J#p8XlH>!#>!+"
    "6=0fT%ta7#uSCKNl4e5<%(pb`t9&f#A{hl5wgYq129p3=Du6}r`eR;srT#?M<l}0LM9f_-&fkK1A92W$r|5;|-D$4S1ujOi=*wbv"
    "8;+-Cl3)$FjkgX|ZQ^t>+F&0HIJp#-lqx_xWfen4b%qvf2?2)Vgoi|SaOtx_PiYVHc)w8-70qYmv#r@-<X%+Oal(&|x{{(=sW!c_"
    "mR<wM9N26fYwZ3i!9`SGlO3<BgVMY*>p-93r-P@>7XOPJZ?qicl@kfEq(5ZJ^SiKGc$5g455E+M4F?x#ftJFLL(O+Yi5UONe}NJD"
    "LjEvF+MD@u^V<OX7>7QAiyKXpB$<7DL3J)5r;HI3`SoWdVd*n17?w$@D=Hlwt}xu*r^1JDvK-Xp@psi%Tv>0eX)*yD5&NqmyaXP~"
    "DTkAcZzEj%#~b8V%=m-lNGENAu~3#WLh!1Lt{74m6B<xB5`SkQ7E753P~?D=S)h1<qiyb>n1(ZOjVn=Dm5;%Bw>!V#!$_?HWt-1U"
    "<&;tFD&zUc82yIznES}mpsEq8@alS^#_E0qU@1#Z00000F+L3#;NZZ#00I5l0nEk%N1(g<vBYQl0ssI200dcD"
)

_POLY_B85 = (
    "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;a0$bnOy*KE({O^n8nH@b$ePcAPB!i4|btr2_TC9zb`z-y_<;IWQJ(nYC8bPGdi1p$QZFS"
    "@*V~;HrSE4@qk$9{l&aimzN4F5!tEjD99ur*{&PW&ASa6<#}QIbzOKE*MTMG*lINL25cM`R$?IlD6m;{Y_jT$;`rPYaD-!Jb@P!3"
    "$xw}U%LmC3J5$h8Tq*A{yPY*>kV;C;(A8l#Hb%lEfhT6`a%EISnr&DcZIdg5;|zmCl$-*kR8K)&D03-BNcX1l#)GTg>}S-QA6gsM"
    "d@2*<Qs*dbOYvd3=~7mK@(5rRj%B9R{eE!`$373B`!DLTzO04!bp6_w-{tyxz$ng3r2o!fs-fp{y#fxSgVbX~kj7L^(bCdF^Wbs+"
    "a;)nXO0{rT5d|SG`Ajb!f_VuqwwE{I3$QYwx_lETbbpu8vK++v(R=Ns!GhR|$Q~$GXb5PJ?8Ii>+}o^pSsS(7Xa_7tEk>eKu0z?7"
    "P^-(>tF`}+!$<HjqS=>xFL9Ay05OWpW=iiNkXo+H%d)5E)S_AtexQhwf>r5;1lX>V>v3jLT2KHxKQ?qYxTPi2sY6tP%{XCe#FIQj"
    "WR(67*_!0e=&sELLh+|zebtzia@`*N&R+B*?Y!2pc$HA-3grVXP<#Bkw?ueUIkr{F)kQJ^1#h8D&^2LG`an-;r+c7CP4S1F)n8;*"
    "*H578Cnx(UQ&--0cI(TdQ&+(O?pBA9qB83E2Q{&8kI<+{tVrh<NTfX8geDU$A6`;PDaPt1uM4UzGKbgC3@K)fBF%k!l6O)s*oW-J"
    "MKf_(WH?LdY+gq3Kk2g&F*qU{E#NqCXcrKIdpg}bz8#egL32Io#Zc?%x%Rm~-xn`JtAP6ExLzEuk4TK>^Xaxc4)Lmo6|`fq_Y1I*"
    "A|5YZVg|?+;l!8<1vnN+i~E*?u*1NrS)h6~4D(#I@ZQTl^INjiINPwoYA+0biZzv@+C*ota%xwMw;Wg{S20{LD?^j1deXU=9v~$j"
    "&t0Mm+0=QCxE^Z)R~F!!=C^ymLT1+=Kxnuy#E+O>QgW_JjL9B(HHTTRbOL4uf3}|8<>>q+cHC?6%_R$C3B#W@k0bwD2>~w4c+*l1"
    "Jikyq6^hM!aRdx{d2EcHl#T^<ZKPQe>r7AsFT9gk-XiK@zIFg0sh^GgA5B1nLygur7fk-)wQnbVYjrAypD91~MNS|Yr{A74b#71w"
    "nh+y@>_^>HdnBxl&&&n=*VNE;hl(YwWrD~_-A==vgM7~N{srusAyUW<y=3vLeKF=7UaNd0ztDSU;9aGj@85;Evp=)9wn(^#Wl!X="
    "bv^OkXgAx+blMH+Giz2y<~+ITQyW#w{>ox%1JME9)7n1%2{oEg&*#6x7R(^|bK=61+T$$Js`v3!w^Sqc`&JR<A^tJcEl-et2X(g}"
    "7&8}~kCSQ`Kr9W4a(&2qBZYyDPmfA=e1|1TUrUg{SkP`?U^j$!-Iv23mjO3SGhVl(Gy91}agQaPgxcB9eFcC;;je#MldLzLXi2ux"
    "|0r4#<?s%TiGMJh0-h5(Th&dbR6p20<H>V02hdbRUkj#pa@f7@^>B<yg0*lRR)mH?al@`HB@OCPaF-j7qZzGLe7}4D4O?2BLLs-G"
    "e%HOP0I7?iknotfM~Q$kwB;)}jhiy)W+=<&y^Ik1OPfQFe!9_7{%ErR(j*;9jYW^DVp7Q0$-zyx3OhqpD$+jhf1%LOB(>tz=R4?y"
    "&QD8ca2_ywU-;f7X7VMKD)+#Lz&nPalX!*pn-lNs?%>>EtH!S`lEd0i{ja9j<Cv2Qj1U%`_DMZd{*u!<J$b#Uz!ZM#*qyH3R2siT"
    "#{?V|l@CM<OBUWyVCOE~cC=^<wd#>H&Ks8bHm(e-fCk;Fh=FT56Lbn7Ew_eh@eik7?)$VXRhii007<Bm^hz6)K?7iX&s5h7VCMNW"
    "wFIpsBd8ecJzkuS_cu0-<_Z4%jeh3X_+aP583^J=WS!6K%AFuKhsSKPcRI#=+iK8$7k4=5$UamS9yAX-3{;GMdy0*GL4K1XI}CdU"
    "+0a`(xLCc-HF#^qB8eaZ-?(__ambE6&A&gO!<XDV-!3bK9Pr&fO@P1;T^V9^YL}=2Co~R3EbP&1Zhx5_raW)`@1Idc!jnMiEgQhn"
    "iaWHP!=yUl3ILCL`pe`q13(}ZE6t)0JxJ9Z1((nxP8xhJXg&@R|9p{)hGZs(@Y?>+SMM9Go4ZA6xT!Lex-sAVLu5uR{k|18u8QIm"
    "lcR_fmY~daAG*^9b5-2~rZXl2_airEp?|E+KP}2a9Oy3*yeR(BWwn_gl*iuyEiP71k<XdpuUfo;hrqg5yo!$Pnpu0N0teQ|gr?-k"
    "T~yeB54S8dsG|@|_#QbKvlFep5_!DPcL{}*gPyJXP-6hLN3qJ#|3g4%c|d=+frenPc4+n!(XQs>$J1(FU60?ROYD}tN{#e9k5s``"
    "Lib>-bvc6N;WA~75A9myyHA2HZ)qv>d9nJ90!)C%1MZfS`#=`wQD9;PV5nOT#<GmFmlTpmJt7F{k^sim2)n?)6W@Ixx6S)#zs4!-"
    "CSbM&ZxK3zN!1ScQ+xgitAk^Z-+|-XvA$(-w={DUIA=_q=7j;5d7uKK2x3@k<KPrc*rkZXRA2*E^AYPG^_>;nYVi91QDd+36_ftK"
    "mPTisw!jbNldHS%kbNUg4AssxI-3?Jm-~w!A;P}uIh;h=Q3;E2Y@r%jC@A1sig?R(%xO;mJZoC!0fbIc6^X_&GQG!BKVh(5V{%zO"
    "d^5$^t%Mbh*2pm)O>NDn*eSUV!&K=>yav0?aYrrzt@*Y5i=h7DweI2w`%A|oc_!O{NFEL-_7OL>Bq1do-2Va*Tk@J=d6czk{>&)J"
    "bw$NN3hNe~Gb*qWbLJQ#hR2qcP|X9EC&`qkF$Tp=i~^&YNqV+J(i*%f(G4+1rS9vUY|2L@nAtAYDUwSXk<!MP*F>gMdW*cP-?L>b"
    ";~eqWM-U-V>{Nt4PrchkEJ~>mj6D?r{DcUr<K2xeA)U#hKa<Y52|KX`4=phfp!cz9fy#1*oSe|0XG$$>68<mrWjAp`Z8#_ra#9I1"
    "{7!6+n*IbUZUh4e=vYlo^AKBRnoi`+ZxC1ibT$ynq{X#D_4!f{{tA9SO#4~ERfaQ2bx<928mltfysOg27k5WJLe8D7S=Zqj@3Dsw"
    "T`=Egx0@-st1qcqfT~FgtxCoPO9u!6v5tJw<)Rv^mmJ!P%W=|bco9&2YZ$<c8+^g&5yTi=iDBS;xDL?bG6%GNE++9+`lM|PKh=wv"
    "p>MM!)>&gzp+mK)!!=I*gyUc7OBKD=1lhvJB@^@{RG!|n;`rz2_57DY%wcR*3vZIX-zFo%B^P9*9@6P9@c0m4DiZ9I^(Luo_H}D>"
    "K{Cno^paP~gihtCx~Me%G^X%a7z5t_r>~z&f-_&#Uw@Wb_`@K!n%er%_ZBtM%@fUy-EjaxSz02l*|C_rmXmIO0eu{pUPpr;-Y{0)"
    "3m{^T4Ao5`XsIQhRs6w!+DQ6aWu-_+eVvt?c2D=1{dv{9WN8&R3h|1+W8vot0=C8f-sQt(!uR+63<=tX424EO?Lj3u-T`H)sM{Np"
    "#UrfYFz-h=*?kt{2xzr72(j0h@E_?J(TI5rbphEoJzmPDJ%$+VdHyi#w7FlZ!iU%3-BEojRdVIbvB?B+|HbIFd6H5n#xsup4P;MA"
    "1u~i0nj%S*!I+f1D#el!Fsvd!#Ka6*U1t|a33#YS<L#rb?SNGnXvB$)%ow4f5UMI1D>8@sFnU*yF0D->Oi%;tmcX*>O)5X(prJIk"
    "Piy4c%wv&UIWXJ>$5gL#heq#E#~S{8#=a__ye}+xr<b9U1j@leq6WVk^f$e9Y~%n_wZkOIkyyCSYyg2;?{WPM_Ey=^9Q!kA3&-Ox"
    "wM@EJQ!jf{B7mi$yYF5a!q(dx5F2A_%-?lGzEQUe`=hgchp9W4HArkE$Yp@je>8l8X$q)WVicCAx3yrm3CNi)1K&gx^_mflokTzM"
    "=!-gd+8D??ySQ7E95`cDs<8E7!fqj&Yi+D_R*A8{cP5(1Xj|qO=plVXZ2-T^SG~X64_Io$ujq_u&GAQ`ETCG+hD=INh7RHv`JUT2"
    "CwSnaR**>nb@G?`Fi&ZtFR>j0o)NkMRO9CAJ`ihYelZ)eFd$PhfK*HUO=yf2qILBz5(~OY!AZlJMo1iZEY;}wm6W$m*&#?@*aRln"
    "blJLW$*>F^&a3-<jUFqS_O;0h9nb*l=*0vT@o-U!0*%ro-k>6uXi*HBvSVoF7(g8pMXlE5Rr22(kRYk1vtQ7Ay1)N6Z^uMRgxji5"
    "Il!GcdhU-$_0PqzVm`)VYX}z`>mLc<?{?dIc24OD^FvV{fgJ#0_p!V<=kdcTstbzytFWe4e<-5vN5&x%=7uTHJ9(UywhLzC+D$uz"
    "(sQhW#<t49BktGZp^eniXq038MG6S!W|B8*3Hw%R7G<Mb!l-`sE5(Wq^iy9?jdlEX4%O-TT0jX{=(lTAEZ<pdCN&qKzKg~wO3rSX"
    "f(fzZ?lC+nQrbv4<iIp04wcaPhUKxrE%9ys%9#nG1blWM7PDbmWN5jrGHfUF_5F~Y4E%)kpb>dP4DTkAn}yY@U|2ZG+_{HUFe<g2"
    "&9_N4s_fxnxP{V=vnF-=GnMpA&rZ_>7T;)7V(~duqKhh3P$jdcOJvNAr6U9Eex2R?<?JJEAUVq7m@Qgj0-18V^|g%)y-F6j&Htb("
    "dhpv0vsuOma6-Q~H>BBkz`6@8--AN|aOem4Cfx)NZ0^65VR%`DIXK99VjUTL+Rx+ZSg#spQw#-U<F^jLQ%eTs<vb($u7&Au0`LU>"
    "ut<pU9?3T6@xP0!G>NHM4kv{vN+0&$IMW89bqF+>X{EZ^Zizqh%obD6jN-7kh)FM4mrR<I{B?nZPyKQytID|~E&dBpzX8{}v6{Y#"
    "r4lMF_$v$ts$(78lx#mPz`2iBpp|iIK`YHK9c=or7D<i|_+;0u5FPWTXJG@~^kym5nN%qT^0focf52Xho9V8Uw56#YOTj1$Gp<HA"
    "P1>{J;I3RlV$vi=SJ?I9`5ajsKZsCHpdsZ&2EDZ)`BZ#lK*PLw7{v35J|6U~>Tx_T>xJDUfDg%W|NnX7<YO^)RDVH0W+)FyM=Zp#"
    "3>kZKJ-OVjNg&`bP!~RD*cmeHz!VL%N%)O7JNb16Mg3TiktK4&NT#tvM-aHz3^RHY59yJFbLbY)O<KU!kJ7A75bG2cUn8&*S3xQX"
    "_XzE(dR<x=@Y`sDGdKG~2bZ>s-q@JzLarmHL<@(3py96i1W}I^I^8-HEDqrQ52T_MI2<gOGw5)?Z+M;NI`P2j#emRqAM#ZB`-Tsa"
    "rzxeVX9x72Q%b>Cyk+kRIkdHqJ~DH)B4Yl*E8~}TOSieuxMv5Ye#s*HQq_#pCTVP=AmBT8>b&Hqk;XKQ)BD!SRubPk0_Lp}y)9%?"
    "YuBO+wZIwh(naw0bjzFxZK;P8PR54S7xC*()nQGWpsF<Ngotam7zmF_KkFoV9#W34X{hgF>coBuW<QdE$y2<U)BBnhHYSnv?eUDD"
    "Y}{U()^i4vusjr+oB5;3yx_`?-&Gc5^eTgW`8ZzFI@ox^w@pU&BS0(jwN-9lo6v}oW}57%(>cEi^CJ30S~pVjQzVF_xXu_aRJWd="
    "$5qs~{tI7UPb2(Qi}q)xyjZ7=J3(FJwEx%E6%p&Es-gU2tL;x^jk=CEA4SG~z2|MFu7hNv<7B;JY@rpISbzCA44zEsS$TyITM6Dj"
    "mZ{T;n(2o|q42uZiugyEfI8Jeww+U<&}y8DL%585q+#UM`>V<FylFW~8tp_t=YEtOt|ucMt2N*S(hF<nMTA#|Krm9qO0nD=_wFte"
    "yAA8bd;A7LQv=1C$VzM?HS5Kj=&sQ!96w5=MwM7U0c2F0+1!~m#s5car0Rb47aFOD9Hk{*MJUo(!+r+|+US=T>iJBs{Fq2!!7o=s"
    "mYw`l22|?EGi(F(5LUW|+|OIEU5)baCUBvCSy)pSCpK`Vm&qJ{FQ3MlrT_!;Kn1`yCE?e{qhH~;Y5PZj5BV0oP-Hs637J$-uGu=h"
    "n?xq5b*p-0ALQD*ew-l0byVHvKsM9)Srz<Oa__1Vsyn8B2}cN=dcvzb=5`*&f}MWYDGoZR;Z#2SO=7-8g`m6|@*z5>k_EuUwb+=l"
    "c|PjPph*6r5IU1&ujO#o1}ZSO@>|%c<1wQZlR*nf%8nk!gY?>O$Rt>BZAWb|OhjHKYL7{l0k^+Vkjc>p0)H!Cm==pNvy%f@;&MG<"
    "7EJNY^;IkUlC?2N*24M_eQ%W;Wm8|D;0VDM`QrIrjz9&>xf65jPdc(76ArC#zd*uTr{Gric*%;;H);aH0B*Tnpb3C@LQND(Z8|Pp"
    "<vgmh>-gl`HP<uc?_$bB?bK^04+_mtDpfZDPotB5t{NONcoa8Rj?vWITsv$yV>QWYbEPk4C*E<aN?#7G&J!`-B|`;?g#K*c95?CX"
    "WGvH%fXBp&W<yzlx@=o|qaOktS2gSM+5wlq4HA;&;o4ow%#z?_tyRjZu!9yEdD>Di)uSt@aQDj08r261tmF4|AqEb`x8s?(3mGh@"
    "ZEZzA2XEtBN+0e{S<YM1otXh$U2xiI*c>UHF8YOzw332!)tN<{n$mB}AT0C^;4ZFs6>v=LI`kAvXLtW#?B>S`6CWERF4g%=t>xT#"
    "zQ)gpJR~fJpym|Jsj$(RobOh>R#ciYMcUQ|-RwgebGwRDN72Fuv=R(9sE`W@FvkA-0%PWWUxO8HToC^QM;tiv%bMSmdKu<jlgM<e"
    "BxeRfU4oS27z943*6;Y5U^`PVAHblTZ|eYar5OvIDh%L(ttYOZMTmb2Kg=}Ekkaro5ZXKGVgaxLiU~Z(W@<bkAu>0zF*{|;IBdUY"
    "pCBw6gO4Qr(RtZglu{TPgrj5lMoKI>{KSAb!ACz{uriZu#DT5}o0(<t=NwGVK9EzYE_<e(D$*15!R|+<F<M_Ad?8I1Q&lQsd6T<C"
    "JTcVS;qC#NGoF1Z4yF<g!47`k<{(0~2{bp&AWB-X<8%K)mlVMn*5WPii_8?jFu1Gfj1-Z4eGcy2RxVsZmJ*fYUYTE6l3vJf(YOXz"
    "?-=lAUMIhLlI8Rx83U*TyqRk#ZKWEJwTqveMJXIN;-U!gyRXztfR^GHc?kPS#mg#7Tj$j4?-q<ogGyVRpl7^(ztzzx>?P*J4mD9^"
    "SDpsSBh~orC8&C_328CL0=#g)9)zPC^T_9L;%h?VD?Sz8I>#AY_Ljih@VUQGt|=4lau?oAq|2zdDD|H9aW!u#mV6!O0LSH}POg##"
    "Y)1xyi4UT_Q+~tY_UB$wxR}@DTMeFt!PI@yX8}}@=zN1=6B!F+25uZiSHTxKWY9pnMOAaQCw2S?8@RycZQ|!#{UKV;2OaOt%$d>L"
    "Ge`ytE8S!5^#rR+5=0>t_c|S+&dKxPa8IJ^g>kdp<4Oi2?>5Xg0gWSzd0twY@l#baBaKx*X*&VzHE*6Bei@6|8hG%nO0LsUR=g)%"
    "cBWd_Rzzplmg?I~+IR5NXrRp-r3i*W=@n<cSoFo_VbW&z&O-iGk<V4!=a#*D7AG+?4@O~}0Z+!AUG+pYjB`w)_hoq!ACYvrU%}|@"
    "c1zp`PQet<H}-A(vF~sNS`<dtDjSCkUj3U?4^5D_t*$*y5YKM=iBy9(-U3cEt8O9HB-tRd-vD*-fdZ&l3e3~uJC_NB6^0`G;-LKg"
    "gO#}|-TYcBHw%wzUVMoMoXsiZqdPq`uy-U1&Q8*gGQB8vQR14h2*7$b_8r{i_ue|$#wTRTGhNUEWxIQYjN|2N-%5(`EQaIXAXpA*"
    "AC3GMP)370+51?~zcLs?ebO_`IB=1!6c=P%>~r<|k^}3uM2OLOhJ{LWB-u)+py_csN+Aq|Onn=~WM$czfZIYWT=B;5vY4Uk&*OHu"
    "#+!=l-UX3tpH-$Z=?vte9UPo09`QK6XI8O^%Z|p|4Y%g3j=C%N48~DgD)ceJI^ggh`<pAYyD2`zuvHs38H*9RNwFeV>7Ym5<$lv%"
    "?r{qbbe6h+BmvWAbPFel;16p6{}($H<-ZSkuIe5@8G>TV(rTtNh=ONvG?t!G3((7~)6~BpF6q3_2V^~E{p!t<XBsdfy<@?NI^_`P"
    "qT_x+E`(bedWRh{p@7?%B{&`a4mT5;PKas&gkzPhT_Ql)9TK<NF+LJtI5*eC@OZ?`JXWN~m~0q-UEu1X%f=FS!j>*-Ux+311ewXg"
    "wq^ejk2u^{Wk$jjzA(*mDrzq0EiXy4(h($x3=75<Ce#oHc!PhZN^r9}Y`ODi<>ew7Xfu>klKugne?$#`l%zoS@bt!K1R)~#2k6Ql"
    "Ka3TBbmFXbb&%6{=o)O6kt0cj5P1?}{1-$$N9op>AdIMQl|9WV_B{<Mq-bO|muc4acW7JArM-k+=k6zUJlcKR0IJrVa~H7`z~At7"
    "&HsEPdgJk4+g=!1g^fdWD+mSye4X>C@%Yo`-FS`OaQ<vNV&chSTN6_|%;J{LoLdwd+h<w+(;?uHJ(0uZlev!I+hTFV$+pO9L8$=6"
    "uFo{WXv8s`uEU_Ctw6m*E;0E(|K=vznBPD3fDA#>c6-xns6D4VkC`X;{ne#bcxLaWx@boCkI7_44cUWP+XEz}b&-h^m0Y&E<ivhl"
    "<UwgmSiExK%{yO5r8)>ywg6}12!l%CsfJ3Y$q@#6ccmX``HJ0|+Ve2IG*IryHGri@Q${Zbz`~$E5VUR@5891%{FM9`Cp(QUj~o?`"
    "@IVdZjo`rW7B9@6-T#Hl(o0A3OF8;t>`Q|BkH(aS`f#5i*Ay-_m!j2BagE~~VL1cNjYHUyD)aBSpGcP{6P7kv+=+XIkB&Onm=Ynd"
    "K+VHBO5FoB_Ab-fd|fCeK7yBvnyHtICE#N^1>^A#@yypOn8|<o#`ICghV8C2BObW81ZqSMP=#m0Xusb95@8pH@IvbMt~QUa6niDm"
    "{KA{he!PWj4%bgmjARYXO>~+@*@FRvbYlZASj0Y~x^(N~=xIR`p1BJHiPZj#(te`IJrWamlTz5Hvx+dOfQ_C27iT*|b}gX;&wT|m"
    "u1>~Sy09@gS<G6gg{ielUmbG96a;@d@?`Z6(y4Y^EK6xxi@FUyqWTM2fp~8%H7-D28TALGK`Pquh(y1YCY-^GL_@A@0oY9dfA4xS"
    "%{5Uo$12_OAZ@(~(_xBE;}SED!59z4H;QzF(w{37Wd401Z=pu>Cy0z^=&#lbTb~n<J!ZDT!7Kse-Ht=z-z)xY4^3onX)fcKFR2(~"
    "xA@<IaaXAOvTTg*_T9g!El{V-@dmTzu$PNYoV-nUI=@6K@TSR+(#sd#3A2B#;4T34r0z5(fx@E7#55I&FF7ZT<^AphLrRJP;YdOm"
    ")BCp{!%m5(qO*sk0?y<4zPX={&IRZ6IZ6QayjD$t7|-SKT+u&+s%vqymSHys!FEv$A*?jlp6$Q&DuxUspfa{_Gr?qGElo>B5I3Ik"
    "E-b~ZnVd$gdNyhDwWAI8O9Smz1Z^9N;yf&_8%>=*vOU-^j9IJ_fagN5D}?D^riqg1ogEdrck9LHm3cGbIjIhGY;_IJe?s!}65k>9"
    "!n;IHb3IcQ1Qq8LIx&B`-{v%$Sw-u~h_8mTiGXK<C<Wza%$$h%bK9kg@Ys@7Tp5xd*@;uHxM~==wqP69Ka}p)IjbrM&yU{v-l=TK"
    "lLaSrqS)2AAI-f1CJu*?s!d0XxTC`D*(jrt2<ub1&LL+{mb?t^iV&zK%wwdc4+bis@$2Fm?4z1guOG%D;GKD7k*N|uAZFFZgFam8"
    "GKTk+Sgp%Y!;L1}lL0fteJc;vI|<T}L|CYiao>B^)$<F~Kin~eiUiDEL+_Xm$2qS&(qZa^kX-ixvE_UcxLqQOe2yMui}d6|!H2C4"
    "qu~exn3_EfS!{Y@-8PXjYeA}<(p5=`*isp62Ue#Xjt-t~AYtBJJyC1Bu-tyjf9^6p0x)2jD-N{fpr5)$xSxf_k(-TagT#4D*Q%b2"
    "L@O{O2p1Yk_Tu;%mv0>{+O7p$T3c8|Qi^Zw#lFcK)pGYM<Nd*O?OM+<>_X`ri(&uKT|;-MC<c%7rR=hZ1SD~Zk1j1mG$64*-qYQd"
    "oJXNZ_XyRKqr9TiX5xthvwpk9VOIs=H~k}snEgzEIL)J_>6B(`ZCNbVpvEm;H>Q+CBVG5kSs<@+0=PzOx7U{-CYS=R4w}>G7E#P$"
    "6iuqh6D+WlJiEN)NpY-_MwW4x|Cbn)yj|&qq`2E|`uMJ&ZZ38O=tcW4I}gZwMZIJ@<gXp%_lJ#f9`R0%N|i-7tuu`Vww;Vj!su6S"
    "vF4k5<C|VYXO@$O;#`Uz+woek>NOuFi<^*{UNg=5aQ|DD-&kNurL-S07)cV|ZBa<I16ln@gZIWc5F!9gb>S_=B_oRpH9=Sl@mDx0"
    "(g4%u$wsd+h7dI%Y*t`FSpx;4bPpvRYqzzzKt1llwi+=R<=3MWu5+n7Ts@^zVDEt;Ck{wHO#i>{xB%x7f;qJ@GwhN**-RQZ4<;6&"
    "kAoUgHMbeoWIStD&nYk-#S;IFKFplms88$QSua9LXg0_}BO)+FXL{}jDA(v5v3bqX5@)eJPj9Ez_88XzBx-g(-khgTrrcj!q5n9s"
    "f9;c)w14;(&k$c^Of0Df6KzD9k;?A3Rc<jxDwtfA6F#9D5m&-vWFmkl`7oi`dnRVw%APA@x}Ra<WhP1o35Z@VPl?F}Z<4*Zq+E6A"
    "WsAyBFaSix@8Yk@Y*jq-Zd*qCfV+O41y0U9F&{d8xq(^dMv#o_v}5TH+cApQDk}d=D02e7B*cp8`u_(?Zi9Y(106~F>AT;xG?AHi"
    "Dv@yp*aMUvQH!_E@yq&kjLTMMoz4Hb99$Hb>0+7cADGl!`vKjr9im;AUu2Af1i>uLl5)1N>HXXjZ6L%)F@8vb#w)`4BK7J=U+YV@"
    "!D)q%u`$JG;WmN%hN&N<Jd`-OeDF9FX}NhJsm2@uF=?`RLv57KC-jR(;}<!Ryl9l&<hQWf6R~K{<~A|IU1G^fe4wAYiS1(GARz42"
    "dOPdwRFIi0Q8Qg1p<!;Tt_uUkwtdwB1eXceaVXq{yW<Q}ck?a<XuCxFU*J?a0I`Y^L@<?`Y}RZw4~Jt1wNfYUBuq}bcTWhA3cZYf"
    "0)Axl0bU7OX<pk7Yu~jZ$&9PQ-^6k|!}HK0Ut(2FC$hZTy3i{Q-hp7}@NGlcgUNz!s*V&xSbY%6lh?3S{RyBH(P`s*L?80#Jq>qy"
    "tQ*zh89k%@H1Iq#$di(@=;)^EBhX@Ix1}Se!zy;}vLO7dx9@y~<ibT1NaT-GE}`0N)MtzbIw&xi&zoLwR43-)!+M)5ubnch$13a_"
    "971=5>Zq@*KSU}_(_rWiu>*$ZMDR^(73i#-D~_V11Q%YOS%e}OIk$4_zLN7djRh`QuGpCZl2mHeuTmhEtKy*iTXgzpFtQ0ypy_NO"
    "<+`E&{V(s~j@UF?R9bh5PcO!aizTvX@8?qG$bbVg3xywe9`kcFLzu;A9(PN<RO3j)7aLb`>;{vrxvK>c^fvtd^i$PeHSp`+=*j>9"
    "sRXL{wW=OJUt`vbv7P=WsV`Dcs@3U~oqp;;Rnr?hPUr#APZ_b*#)<lH3mYTx<T?^ea(%wqqkwj?2hFyE{z4eQ3ohB2yc<!yvWb(4"
    "a-+4>zrKzzCwS>eK7H$p(|RQsBC<cxWzV%uIuN8Y$xuFcK;@W(mNG?DoUR7NP&1%(nN}O{f6tbQUc@Xa4K5-edXsd4z}mo(Plw{k"
    "7(dpsV(0?8F6Aztn(!D$X!&ZyLOpuZYWDBJ1fw4slrXohQ$j#SxLIBuWMc)3AoT%Q`DVg+;?qVAKt}+)1d1-3nDvyp@h`#0M&ru-"
    "`^#{|GT>Dq$X1eea1=REK)jS;0!Erg50CFClO84dmJKD7mSL|kTWgD(v(II?Tw|zUeQgKPzL=IY>u(8l4YpP=CqE;$(mMdP0^Dl0"
    "<PQDmPpq~xF8-?kfpvXPt~W@(+R^9s3turmyIv+-3&yWb+i!LdipM^<Oa6B#H(~e@nMyQPLyhXw6zizz21|?USU=sC{SC)Pq5Heg"
    "ywqZV7DVTp&ceT*mpy!wVvO5R*tzE<GMiNq*PB1;zDn(tT~>Qlj?tk|doES(sT3Mqa*!pQ+d(&+W6=lH_Bg=@tTmlK=(*2Z9l?k&"
    "tCV|X_8w@L`K}!#n25P5vShln^&Fnji+Isbh#J<-fC~Xq1MFDDee`419a(2RG^^$+agfNN;$c(iA7_K9a5Dg^aJ}>}L_kG|+0Qv;"
    "6_dhp)Yy0Um5U@-%G9zb+Z#L9A<em59W6xJ`6oaW^7DrdV_Vf;k~Y37(`xyJuV{>C_dku#OIWrYT^aao!fLA|-%!F*n1SsPC>B8o"
    "=($8S0!4I&2t;Qw@B@V^Hp`ave(KgZreV=^7BP$G>pjmEI+<i_+b-9DcY4TZv#MrWN<6qiBIjsz4zBG&*^e+)`#2=+85j7T-Hht6"
    "><?LAGPBh)0FQVzF-!N<Kfk&Va?slKQR!UoRHm-Se9v%B!6=*9xlsx86fKtDJhw1BY5mt4x$>=epr=o&kQF$a-R+K9GZ!}V0T9L~"
    "U{=d<Q2KU}H(B$(={e$Wj|JV5yrVIV8aMpbOghcQ+#8Nzxb~O1?b%JUd3EFTUkQ0FG9AFv-=<@a+RMv3v5<nb$H;5ocNcY$)!GV3"
    "Q*H=aA<%H^uYzOl-EVYn`YcS=mhuwl$$Bu1EW>idJz$x?Kg>60t;5n*dxa<oEWn9M=Y?JYy-BUs8D=A8hNPzqNIK7qlo6D5j_x}z"
    "oBLk%e`~mQg<$MYm0Q0oaK(Eg*tCR&Z(Uj)zcG%OF7luQ{)^*Ql^)C1>!JwC(I>35iJ6JTI<u@OKl&#bj#zgvw-jh9vsob5>xXCu"
    "&$B2C96U3u?<m{xQc-j&DB}3?ArFwE6gTzSv+R|P{x)Ypl7#}U%YVfXN_E|z6)MA<-)ud&_8iY}#=W<1J@n_Mi|XT8Jl1Yu4fuG~"
    "5VPopEp{6<(kQU`PdC{Ho~0OK`9w_i0xu`2mD_%%E+IgxHq<9;7V{Kn)Sr)2JRc_qO0?YPmfj<u&-kV2=-u8h9ZlLrU>&N`<fPCJ"
    "<f~rk4CnjJ6)7FyZMs^Qy$!^C^b5c6YkaJ6_UHuldt)B~!)60PxjZPb3~iUF+dY;5nz5988;1e0r$I)BGKLYh34aw#;b>(n*FWt#"
    "%ugiX?DB*p#3tI)F>glgZ(A;P22+$e!c-^7?CN5YC|%KKY8@$(J;$0i*yAoQLnEO5PpLJG^S;B*%<vv1jMOSZDk+uXz8(I9^A65N"
    "oC&Bt{ukn(a229oU&%*{WN3A;K={Ys8B7-P=#$=V1X~q91^#x>#6rep_u}~_CyhvxfxM)(M<g4PgP|7&JHC&+=~oSX`FT?YbnlKu"
    "321)VNjG^(ZvKrvaCon^gvgo>YiTlFA?0YJ)JTD&WBZ@8gxe`cxMZsa1v0dE@pM{>0kV1-B`!CYeiqHDJo+`5+_N9XqR@1>olS|?"
    "oBl0`JM|ubSEfa%Wz59xS<*Dgbv)=y2Z)g^>+B{f084APfF5;&8ARVO=0amPin9vOqesS4x5kUd!)!k$gD@9_Z2(Wlj1~S&l$YVf"
    "e#ql;kLW`j^54W%Dg>n0C_Q`b1c_#EXyUy2-isRRe-G4SV*5(o0uCxSC!~R5%jLB1oV4>ILP-Qq%eswnu22>(9FS;2=Mc|N!<$9W"
    "7D}w7SXXWth?90gxxqKljMyd<&KS&m2nt0l0%>IxUwV=p?ZC01+}`Jp;84Ge?V;#WNyPY4#>nse0g1%0B+Z@oNX=rlK_t%xn@8sJ"
    "nZed9`%RYse2Hz&<*p2lQ8yv`ipKlX#=NdDT^)QGbnSmeGXs9zaQ<(43X-RuyCY;*)by@M|Mvf{Vdi!JnR`-BG%d1JTH+cq&Th%C"
    "e*cnsB3BH*EZZgVa4LojdYWk14muv`VoqV^7a5N-Z>q+I_~TC3Ju?2tF)CJ14t<=Ra0$r10^#AQ931#**tH2hl?}#^xczB~iWKWC"
    "7c6jsIVKgM4Z^mQWmzGk`xCfqUnF;iSdxI)j~uGmWv6J928gWYLq;mxtQCICeDOn&&&-*x7+3<<xyOlVPVE?F9}TE)Un4YG0#HJj"
    "g_viQ!L)SE{PhPioOtksB@D$s)9xl^85hbYdA4PC+2@lpAwoBT>G-7Mw*g}-fzonHMM7r>ggdG;dl4yLx>j$z%I<Pr820^T7(k#r"
    "tqv}cqLaHT^Ed~m%$>~n^wnZ*X#h5bY-@|cd(|7OFAHzy<i-CE^t&G@<Lng8nfMz-JL`)AWh2}$o+zJV#EIeM&CNX5$Bf06#^MY{"
    "h=1eE;axg#KF5Pewc+N_$&bVWPbOM@VfWX{V~J%;pCfKL=i+I>2<mv;tl0HX!lN_Kp*F$JsRfJkM0Y@Fa(bcwuM^$x>3|Coy)@>r"
    "olYjX5&cwB-NAHQ;dA&X@|kW>5|hZoyynH4@O5Tbh4Nud@E0I&`0RG;eo6~gd1IhUm!ggWWo-gD`Pm|kq5t<!1AWMU`TzG&Q$$BF"
    "?ABmW+eIa1<8AizP0`NlO3ZnTJ(o0_)Ia6PsAm2C4*nZpAx!c9mN)y^vSCBa*j-(pDty&lm{qjYOS8(y-)8MKLDuUbVy4ok@(E`#"
    "$Q(?Sx}TE_CX{`g*Op|QLL%V*xM;4N6iW*Tud*~7x$3InV>KQK#bX%|f*JPV9@5r~s?*v!vgCv|tY6v{c`qgxO=zi#hB(9iH7mn8"
    "uS;vZo}@spx1zSo+<a`puChiTvaJy*=9xZl*$1jwkA8Zs{x`#7K!kneBl{cXaw21D%w5@3uM0(h@$vlqP$~|L%=f_{wjw*p6q&22"
    "Ws`cd1bIz0`kGu5T^%@0OCex5Im+)dgp)Uq^~<Tn^-t;yyuXe^z+quu#Wn8*T|dC&k0Kx~m(5-)^cjqxD0cYWQ41Q!4~TudX*^nF"
    "(1bC;+ZtC;c^VvL!l;O5{PSPsA15^m>zZeTaqT>b>>>wp5*@f?-17BDw~m6+bwagPCA7&uJqIxW)6w=quf5Ji)Wy%82VWUE-$_{&"
    "x<ak72XY1^R`h&a$o;Z>_=D(bMx$H0tie$B2iNv)%feCI2DT`DLvre8%rUmp@f+95Hzyul<z+k|S>Ocn`93Z4I}Z5aTRC(=S?S~+"
    "E0+Q|wEqc)tV9e|Tm3-*@NKn6glXV1Jkk7S;A0TZ`O@qO`F;Mrd1-4eM0FmODG=a7ZPOOK1eGn-5^%Z=QxJhW>*y~r-Jxf{#%s(%"
    "7_HdoRGMst`f=8~Gg!M0;8S5u_<Qz4W5ZE)yAiau%0@TH)$Q-|=J*L$WKY3=m#3l9tqiDTP@eZpZVwZLH}M$S$`wt|<MOMl57$O9"
    "oxhs{sGi&QaU{TMhVIO(@q*~ROt%9Wf^{|+ov*7;MJoGL=_?{X{k@BhYEqDkQBkudgB>yKNi<J|&(r$i!swS!$uP{ZBgt0oc42$M"
    "@Ax^e3?os^l|T-Z+x}faCzUBSrgpNT(hfB$02zO;!G4vcuDH0nkD5K2qb?N(?h4|GmI6n#^z%*H8fP^vF&#CW8jKP#>MR}V4*<bn"
    ")77+$-r({QN(7{vs;#H})X8Hx%%Ta2>5)g@1UaUX_BW`rO9Yhv6|x~PmY!Dk6Qg#k5og_>0TjIpO@lRcubetapw%H2{^T7&q7y}*"
    "v#;+B0O#<rNmme5JThqSPj(7vZ3eoyRdtO4{Hi+7fx!Roi>+gi{WN8jTOB!ZQE9Exh-^>R0eLRT!mkXgrW@vY@_!1Zq8+Rz(?xym"
    "6Vq4;7==3tma{8(IGxfEL?usm3Y|9KM>%yc>1#+3AC*r5PEB;mbCF;rZX&CS=xqLEfw}S$j%zi4#Cx|gWZ7f9DXq%v<izdN{Lys<"
    "Ozv+nMhlqoE6Mr%ruNDGkPm<W%b5uuZ_TMYMKd-l=~NnhHcg7MEFdqReHf;Un`t6r(Tv%|0IBZID~1*-DH$yzTu81jrb#LC<8v0#"
    "81IlTDtcf_Gr04}pS4dRb&uy^-<xAfxl6X7%FNZvmz`Ub4C2HDPv?u5bM4AYR;F0nb&(K}Oov6TIp-e7J>{)n3`=z8p&?z|{`)hp"
    "JSc?qdNH;kS1I6Rb0lTI_yOp3*_6EX0)gwQ;tS0cGPB5Pjet}ENGz^%K(6q**u$rH1NxIHn3nx8jORV+MkDKbbj76gpyaeLF)Xne"
    ">HxP8-L~<+L8=4u4)~tBD_~@o%U|hhg!c+IeneDzDSk%IJeKE_xI(1+Sa)MMctm`wzohz)TMTv?@X-q?-rsk;y;vtJWmwVXil6n6"
    "g$u?Ji*ozlCa_Gj8+xDWg>~iI@NmlzJv@AkHD_0&PGuB38%e(D+TfSAO>+vDtjOiv2dI{}Cc%Ko=vU~l3YjO&B8RXS!?N@}kkf*r"
    "aMk3`JBC73mlsnFr!$X6WQbpYgQsfL3TFUwTWN39nSwBK7rF!try{&+e69GNS6EV0>p31T9k^<X=H_Tm!8A@o-c`I}o;Lmd$Zif9"
    "JMgEY`UXpWA5aA!bQB`5?aN@tweVJ>#?x2vay#$*Y9j^Xi2*n${DIw5@ugO6d+Uq7YfMCq{plC?oGjA1e**HSCBZ-&qE*QZw%p;*"
    "bbP3QR<w7U4PJ6x>9H^D2a70CVHQ#?V4GMYX(so}xI2eK*rxQ(lDYC{kFdMH(iJak-DVVF9FL+EQ_bmy6ovPI=ys5&27&Aui6}zX"
    "-q_Is$WrYW<9s5GL}>X5RgGz|HjF)R_n5ewjZF@`X}oy=9QcO%+-oasj=YZ~*Dex=hkU{EJB*{R-9q=V8*86Mb}_5;yC<(6(|2UP"
    "Sj9>R8b+7>6cC>bf_6u=obH?bLcq31W>(E;?LFz|Ye+Zr8t~Ji35!77+lbhu;l^~7D1$2PVU@!o6LEG0MH2OIlj`?9d3}||Xox#2"
    "&V))D>qON_e|Zde(hpf{a+~<(1=Vws?nnYI1Q$9i%xK}dg#|3Z@xd%OFT2g1NjGD)s2Q^R`94cHmfNWY2b)dykg{OA&Ng95<BbU%"
    "xTgD+>jH9P8_Ij{)_-ADhIQ(}?|rX6KEy6a2Z7^WHnL%VbTrhrc-OtlaS%uK-8>&+Tg^~!R$|Gs@}#Ar4?=_!8aM=K&HMiF`{w`%"
    "%YhqVg_<Sewr$s~M)F>bEjG3MI9=Z9gFcvb?XjilX`?!1=byS-IC|UkpHDyGqb`f?d?ABX0+I>w1~C-q=+`%=EyvUkz~Gp>)?GP("
    "U@8e=r?z}!g`qH`WYFovd2Q2i^FRev^w{l$l6o8s1lP2iG|=8Cejz;5PA7LEj(<C!g$f+8LBi+V8@p(5>6X&f8jC>_ZO0NGxwKRU"
    "?t(jUj{+j{W|SVRubRUouGUz0eh>vr2Ia4(7(Gar_!<w%v!*}yrCRP4px?3gXV1uWTx~+rf*Hquj6H%?lQm5Gi{-9eIVYM~VRWy;"
    "c<^>hgEVb$4CJDMoVA{!%8n&#v|8kZ!ao_px|2p5rJ))4zXXBmm?beqN$Dq=eQ-2sdf!BwzTNLUz?$|x7Gm~p6|AyKQXyFl;1(CR"
    "Dm;hw3)Jjty54b$bXg^+DWKRub;<}T=qmgY^pin#JUmA#_r_;PLGiomh{9eDlTSdcIBV)BCY?ndyDJxvZ)5yF%A30!Lu8303{><y"
    "h}BTF?0PLFCV)IfT=i&gspi(9R%`|3suf2jfE^~$0Q3aM=2DnG!bt6R@Fg|?$){+Fj5Qtv`4S}0&RFFf2rvha0;Ah0K|;F1mdBqk"
    "vr6xk9L@P1zrP2%wnlSgHw2Zznjh>hZ8yKXkmV@;Kr2TjI*J&)@j6c{I|jRT#RqjZ$%Wx^vp!d9Q{rw9hzf;QmrjU!!-?4Av*dQ^"
    "?d_JyFG1-|ASVH_oD1ENOnI4g;Ooa@S}*{w7}a6qZVfUU%a3J;I#*19R9`iu)Z969g{&((Bsk_pd(4AdS6jv4=ASmWKi_ID#AMn#"
    "(itT!U0*)r{P|E9uAk$EM4x7)emV*hkpEz_h8{s?mrK0}^F%jM<HVt-2(N-qznO!6Vv{|YWg~14TN)3CHQ?ABd1F4k8)IG5h8V91"
    "euY0XMzrO$-@PNrZxBcJZ@k3ki6A%4GJ|8gwHqUKaVGpp<j(%nI||2|wpXyN05xgonr{2#(1#bhUW6`kKs(mQ&9)38sO!JJ5|R8%"
    "fHIh_cT0KkOFgpr`E48IRslPeqBbuXN`t1TRSR=o)eJ``Cl6^mi&ioyO<haQRVTbHz)8virf@@Nkkqa5SmRjalAT}fZnBrE1hL<E"
    "lJODK>VPMF<<*mfzru~jTgD@pzGn8=C!{t3y)V!fMS>;m>6AR0kWTgyd<l;_89YiOPOc$|Tvb@laBV2M6FlH`YKpV^F6Y}?&C|ZZ"
    "Ofr1*Yl5?!r|G{Xo7-%l&fU~Ao)hhqTJ0)}P3C?!%n&N7E_sgFTQ6qqV)&8{%DA=oh^Y`YBX<{{UMW0b%%fdYBHDGqGZ#Nl$cJma"
    "#awWas~YZl80z1&9g47=BA?ZAkeKP;Xz28=%90DW?xTD&U}L6`802>UfA7<BK}#0vH}vre^dPp4upcO6bD#+8g6q(;0T=RYH3&PL"
    "FX+3}j7Rmg9FcdDb|K_-j+unBsHu(%T^a9M;3g?(2`m&~Cu-D$Nnj|n($>NX))}NgZGE`aG;V=0Iu#5-0s_vJ)(x%YdDP*%5Au5*"
    "#a<7JSg!ONGS78pKp0wNKJmY11$5vBRrHb?TqwYS$;qVtJ~xnDpGDhRJxvEm(`Y4WN1o7A%Rzryk0gK>s8TK@CI>1W$=`ivus4FR"
    "kL43;wB(La0YeexzoEDVZ9#8<1^6zpc3D;6{5L=uAxa|zSlDIim|T*?qdSj6{?ki+I8omzKu2M#vOmkG`c9>pCvBu+f51OuYiJoD"
    "P(*cda}h(*Yfy}S3=P2Z!u{@id^g;@?+@f9S<M3ga*+b}OURl;IFBwDS5AM`w5|C48K<;%q^Rf?a{ul`F;0-^+LOOg<l~F;O8Kc?"
    "fFGBXv`R}v%#jkg29A<mW8~~ltlNME&W#i$y@6!6LWpZe{QZHVFD4!=V8!6mDn5Kw=2_zF|9(#V5nE$?Do7gOZTn)|fxkHbkfql1"
    "4!1y)^!pr1c?a@b@xi7`yww;7j6pZ>Brs9jMV^6gOOLgfs`o>qE;!_#-NMuYx7y}oC69S%q%m16@OU<R!JFPG68+3!srA8uaU6Mj"
    "T4Kx!dk}A@mVGbtBd7&W*w~1D5$(@E&rdz05d>x#@Gm=yN)oK@tal_T0wk*+ZwQleytu=fe^g3=s3gV3yjya!gTxg<jA)!zvMagl"
    "(gvVNUlXWDmQ=?m7p|Y9FzFbpbX~94HKjV5#R9*j(j5MmJVA`s5?!R$2UIAxPByA4Kj!UY?uar*o+RaC9vo!89|O_V()<%qJM56q"
    "D8~DyEWGB^JEc{>M)kZMUC+pnnGf*KF=}6#kqQa004!t6=Y1F=<D0fu{M4y+V4Ptcp$(p3xpe*!M9rnY={zurTW5ow2k71930=@I"
    "BS{5G>^v5y6%t|TGpWLT0`c9#>+X-)CgDw|9~9Rz>uSpthK#Lm(7zVB1C%zUrJW534zLxUB!KrPbo%dhg+~!c7BN#0G~-<zE5yRB"
    "cbjF1SputK=~9B_q^v?~tX0rcJOy%ubQiKa?{&JZwS9sjB~80%xi{e>QW+5ktc|~DySn4K*JYl3VI`(yEH~uqYJF29t8nTw(lakG"
    "z7SXg$Sgof=+^S^D+3E|%_JJ&kxh=mD+)#d&i)JTPp8`6s=L)+?2&$@2~9D@a&Sg9g|<Z+m=JRgb}vG#HZ?z-Is(d#@pp>J45IzZ"
    "g@1Y7N&il8-M+hw`6^2fqLOe=dO6=XCuJD}`rG7c(n_;OZ^=;jl-ly#=0U!@H}S+%1N=0;;n7_UKrLo5N#}jkpS5c@*}FkQxl8<|"
    "%i9X<maAmo*TE3-ZQmVFMhoQ&o|E)~lZ+wG32Qf_E^G^(Yg32Dx7eoS<J@@8>J2Tb=`l4|$=mu0BS5V8)|-j}d0C{8yt{{aY1`NP"
    ")<gEP@8c0>3<afqL%Sd8&leJG;ch&S{V!~ZkG9JAzwH&Dhk-@heXoyXJ&aZ@GcvDTe47~a8T<Ki`F7)AmkI;m3zy@t&=%;DOI8a0"
    "V)k_kd2FyV2sekimdlLc)+ZiL>zK?i=(01o<S+P1)B(pb(;9;VJGV3tHx7pN{k~!po051A1~oSZDL;k}gB{yM2SHFNisLZSH!o+v"
    "TMqhX`9QI;5Hnsl1l~G1RA$atkZx&!7AK7hD&_QKC;4TZpRIxQL{FW&<vzX2%l$e29Xtoe6=gU%%KcGz&}rf}`QZLvB78&Y@^FU{"
    "T+v{`A0hZR9pqEq+xHNZRwD`FR1GBkN7Wx=5PW5@hbRg)P0^?fc0Khc@bi&slDxtZyfvBUPfle8@H<%qt&a3Z>BFhKTQSguf)}-O"
    "4|q}F+9q8*MFK!1UV8F}1#lzS{BVm+%>k`zuce#`P;1Jun_fN}OMpbR8MtLJ-|jf>pZA?On?H!sD{Fv;iFT04h3TZN4+d=^2Dz`="
    "W=A^)(lOj%Av+1YKAI+$zgNbI>mKdIzile{tW7fNKr4T)CRwrh@u5J>$o^sKA@t&Ce=`lAO-VNie1E!u^YX)ghh0fwBOqd-sq#U$"
    "kxDw;*SU_l<`bm@5{LP;=k4L9W*>L85HJoO>otk=5A8ZqkjW`?G%{dp5@SXX1CLno^Iu)({`S=ige2WZE%~oKz<mKUS#i@!zoe4$"
    "uzJo^J%7Kr`_u(`?;K-v<c}})4$Cw2M*hlasY>R2<8dL_Vv4Z_ew;-@GS*h`fxJOVMLyX{39nO@z=rXp^dap<Vb3rr`l+(rY@m4R"
    "P+@ghTm4J|n@F3_b0)b4MJp?2I`3blQbxLtxP`MWJ`oiA5>+qj1f?A}p7tjt75==vTOT2f56=_Kt<Ozizpn23`|H;rNz}a6w@W&X"
    "E1{Agu~9B^FLlmHad>ioe8~A=+RtDgdw&M|TinWeMjs>3RhMH+F-<Urs&AN%Q!Jvzpe5_w?;rGFwi#;#v`F0@zp;EsJmYr)4RS6V"
    "f60i_#A7M3+mo>CX7JyQb3(m_H1YjFpLTPn02>wj7)qW0-w5-a-~%1ob0=aYSw9@OyY+3|q-2M2SUN-}f}uV~&ppDh*By{Q;ryJE"
    "yS^W|tkLbIoBknuF~hPI*UY{F@x>vGxq&K&>L&=DZ|VxaPybXDAj(8GcP^Jgy2w@@L%b=2n#+=zYU?%89le_0Bzy>YC1E|Ue(R&X"
    "y~3!Qk(7iF;fsX&Vzyc`$o#t6c=OTQqmj=q;{v7e>`yv}DA(&&%Sy9hj+7nz(r#GI`;p*^ir=2mhk4r&2+~!86srblJR*wk(qQ|f"
    "4>=cXIBWo~s?9dxku;Wo)AtXw2q99|EBwwGN6LbOluA?5jJs;UPbjENG|y=PwPOMwYp$BKJ5&GX`az>?60n!iZ<RqGVDU8}l32k5"
    "2B#x)B_T?ZG|F0ZI#@M7_~kaa-ouu5`+2^{;Ep;9_noiP0ez92Sl@#wvA=4fqOeyP@Prs4&nT49#PD5nvTS!xllrp0Y8u6PJI!7w"
    "2X;5Ld0UIDYTJ$)xH_9h8I;n&mcIGQ`vHE<3GLM2h9H?okgSC3M79)yD(*du`47(aBsu559)V~NjV>c`v=TqTXQ0^HjQV&U?kYRo"
    "YlWCG`Om}oz{q*wNc?OQOo{>1YTY}JNp7ZbF(ypvPgJp-FInN+R(2?_zTOh@86oLvc+P13ZazKp0%Zvg|9!LxxgO!=OrcE#mcXp>"
    "q*<SUG8Y0IL8XuMxS4H7Bl!c)@Mf7?XzS}II@3TV7S?Hdst1j`FEHgjWNpoi-~M`~6~I%6WF3XE)xkob*Zvx&xV!Zg$a18tGSvX<"
    "Bn3jsw`p4<z;I;L^8SS}3M<Q>cGP0@3RHVkylDv+y7&XszfkKR?Q~;QjXp;b!-H<SdcSiqsO|G7);)5&m&FxAEzcNy21V{Ov%jyZ"
    "*%KjJo!Jv@`oFD-StZx+Fn~(6*6#Fom2pZdYWK(vOUtGdA(l07qNC~Zk7@J>9FLz4%MdHk+SZv|-*~PZ2a5*3`4-bWR=LoxF+Hs0"
    "(wm5UYL8_P)|v9$Iw(GFiJ;7gfWF`OaMVAgg1}4!I*aBXC)LWFAk45Cnek)I-brs8#93L32e<1i6<aLC2pk(B-I4&;ak@#G4x7<1"
    "Ls}1!W}8TY#tB=sjwG%=(-O5>Q@1XyHlsTtE_oU6qTajJYy8Z*$LyOkXhhAN7>3Wt_r1sS1-)13P?Hp@0MI@vuO`mNjdQO9PjrOr"
    "v@b8FtETao((v3b4*c&wj4Hx9j<O;miG`E45A6Mg6{~;fC?=%QB|BK>`|17<-~n_n5PUtC0}o-<7ALc=_~F~b-&&%T5s181Q80ko"
    "^6r(biTU&I)%W}^23wr9UN%F}%*7(dUcsf1mKG#S!}^WKs@9;l;CzA}5{;8N^_k^o=N38Ts1A+mE417{SEqbvU3stM8Y?XoXCic;"
    "V%gptrH@){{fl#d<$tLZp^x%a^hk8v<(K7TI*hC-+#h5cipUWO*TQKJk@^2(BA*_MEj&o6TFaXWeyle9)P;TCF3P#Xwx9qe`gu23"
    "?-Gqb>5YQGM?^C+!(TqBooOvo7%z61_C%Q1&6XnnW1vd#Z`%W$v;hmpqz)6NCn2O1oT^N;0q=L^H31{vm-wHJ>5@Ntb{a(h_?yc!"
    "G9MZaIM?5fdi3HgED)SL2-AGf-scW;oWO0nqj^B!{`ga_HzS2KVt^j4M>+AxT3j&~<~kM|q3ew&r0YW=wO&8?lgS|kwakTc{Twq)"
    "u5!r<gkQ{WI0J{a9noTTOD9sML?)|gtC$1#7s55vil$WsWpY||k;pwn+(<<sAFWC;pvwfZl>D&k3pfg{0abRyM!S3>A!NxnCoTPr"
    "W32mn^kaZaeNe7cYa8%(qVZQ;$w`M|Me9m&mRu?;+*8EQaB&+?#t_G`J4N&0*UdYFEnkLXAG*$*>2Y=r>W$he^h>Rb7zI&Co;oXl"
    "if9Aq)S?Q0WvV!FsZ7-?#Tyo=GUN2%B34nfmOxq)d!Vh<+^v#F;zfdR9X{BR|8ytK$_YJf&IW-7pF$cEH;E6H;2#a3)e=44dUGM6"
    ")MI=<If9X6!_|vOg^U^oy2MFNll$^fQ;XHMGQXrgin!7|1$5pKvP$e=tBf{?d_fSQ*-AjTE~klf{WeuQ1OxB>`#iaDoW7$xeS#_M"
    "+Vcx-QWVT9oCWK2oKCyLAXecO>>zTHD61(ig1YxSX<E#&9m<}F3Gdb`Dk}AcDZb1G;g~kpxhBq`{lMD)39#c^)6!`oK{3cH39+Jj"
    "d56zu+9_(%bR|V1>P+EIJ;nWe2rcr}B8-cf&l|@i+0TE*T0p&ZG(tHKL>gb3+tVXGS-z1vhXID442cX=@*}%$i5(p3DyzAs%lGMe"
    "KzPrZeO8cK<BX~)0tcQ|m_Q8>fo!P((e0Z+s(Wsz!P?K?ZFr5m)$smXQ1%1v@UEg0AT5QcbT@Yn{iEUPCy1HB7-{P?296s4K$rL;"
    "hdvyp)P%A$Gzh^IfQ*vD_%WR));9GxyPb*c@RuZ)AIxq3kp%szIAK)Ozl5_Ps*i<=K&5gxfs+``yKYzcn-Y|SF*htBH|O$a6i;@="
    "pTI>|r<ZAOWPz}l&sa7+wSS{!v7IBTS?SwwFRGl47B&FGTtS4s_^NG6G8qidINZr)%ADWRh*8!b<^3a#!AN%e(`k4o#RlJTXE!?b"
    "bkAkK0h>wM*n)}MkV}CB`>n^LJi5@j{~*wExQoE;ybNwCAr;fEsW1&!#Z06oW#=EL*pG+khEU<E1W73~B07BXTG$N-7z3Jckh(;Y"
    "OG!5u(le`j5GB+TA3-{f(22)45WN6ZStgH9Fr79yhE^;G_@`0kgK`lUifZw&<`2tn8_9+Wn!3&M4g`Fk`yJeW59x1Q{s0{HfD4K!"
    "uRJ^hQa9F9#3|X!qJO0X2l2gvxLJNz0Y5*XvAhrn$`whA@c)G*gxG&7e`<%AG71}&K@QR{Lz&x=b|lZlU{pgWbffAHugA-~1wi8="
    "RFNv?pxhaYj0w5hX3Az_SpN)v&m<gMUoZf4SI5t>?426~c{eEuOHoqYlQ7Eb{rk0iib*<TkBs=84N<^PChx5*^$j~-=NFlHy&!;|"
    "Q%YS`loYhL?`Xk%u?fFQwr9^!t12u_5+gZtINTVP<Qu5J04Fqj?{1ePxU>{^?Gi)=GL~-~IG}t<CnZizBnyAt|K!JlVql}i=?TVa"
    "KWgn1RJdUjE-KAQrRs&w8FVLs3ElpuxarK;!yH%Sr=*ID^ET*-a0D^2GNE3fZdD^PpycBR1isvl)0`*uKbU5%XNcc^VB=Dhn?Aod"
    "1gEx5{w_Om;QKqSt}jJKx8SJaA=Vp|^G@}3Z}4Wr=BqxmwgXwt))^E(Xm2ti);2tR&seE7qmXq9?(iy^6ttuD53bQS3RaJxs@waX"
    "Iae673-nv+t$!PQBXvwB%q0io01yRGkA+{^E}U36W3ILjL8^Q357s^|il74x_)IN8B*iaE;V2Q=&0<6EEU4ZF(T`1L&R<XN=tkCp"
    "wDIia^VNj7NR`k#T$B)Rq5_+6nw4%>VoZqo@<mZ;uh^yMr1MS6Y|niQM@A3F8W#y*d(<Jjg)1l&xYYJ2*bSp#C7E4OK)%QP>_^S>"
    "L}MwNBXX2{)H*X~@qfW5*lny|TE~nYfHA3()QUBFV_&Zo^WFoYomqE*ygpi^Y93liE!0gJEvsBv((KGP-Vo2YqD=#4GnuCmofqu`"
    "-m|yF^nUPcqiG{{>CO?ecAyl^MB83Kr$;xzs7BcKnoCJr4XZg1_Jg6r2GqJJ7xwdq*6JZ>%WCiYQ>KRm6o&pN3Li6F7WdTv!|J-d"
    "ag9kA#Pnj8MW9GGEZ%;wmEfVVKT~|Z#cSiZ!Y<QdQ%)X_G$8?Xxt8@eSUV?6;aWc(^|H`*<Ob0kN-6+MmHy^{we3eNvI^*Ipv~KC"
    "jSUdiZM=p9wl;DX&W05oXt}!)z%SXcl?4Y1JpO3kR(&pDY7P=#X;*>x3}p77f=TWL3D{xyADb3*Yb)8COtzVDX3mbp^cKqEknG9)"
    "@$m|5lVr3HksSM^;YZS*gm)b9gdJRh?Rb)?E73}Rd`#k$TnHdyE6`A5A7M0_Ho>rS1}J`HX;Zli*#Ik3dXIkpnm~NsrvlZ>iIWZm"
    "p!yyKA@W~QIU<9qCE5klnNU#T>^)ZWiCpZ9+Pl?joLI++`4m%Do#3$V&r%2-NS}tTs29y6M~F5HT9%18Mlx6_r3DJ<aTEP|e_q9_"
    "&<#{Qn5JlRg}7>(U$yrl@q@c}ro~t@P{OZ13;S%}c$}s*CsDjn>ZwL7PmfNnhhR8HeSwx$5KrQPkg|cehWd+WAvwVFMC1D8hdMXV"
    "<OQG3qgE+%TDqPt(^ErK%)_KZ>)Bp_8Y%3ejHTKKUpNFs;#jfS+XWl=9&6M%T%rk*{=tUGxa6l;S!h&j`E6PQ{qz(Y47n%Fdy{or"
    "zH@xnLA;tO){j1ZA83(Wl)C4)77xyqEMf=TW^f<<co2NR6P9&AgEF67XZbD32TS1<F}^Ig?r4O$giGG=l%D;}4>E6Z-S6Baq<B_H"
    "kI1Iq`HKv$S`Q{*WUGB)>?M@mJ1+Y>1b(J{FaxBq8qo;vHZgD36LJu(hi`AZ`3)AVxc!J&SS6|EiKG8!e#1ul4#*r>FKx$-CI`2P"
    "^>iHQ1e24HlETbFLq6T=3RzAE)gJusqGP4O-EUP%F@|e+VD_id$achq%;2@vof_Yzq?ks{28&)I8rBHlL`QM+HD}e4=;g-@j`e;J"
    "dSq>)6_6XP2(&4qSHrh2YnX;Z{;mR_Rt~ReQs|(KM;=6*O>)w%|Ktzt=~y4Qc2a<JPV%Z^bPKg0ve3YSr>EFnhmJzY#mQ`04!bC^"
    "SSA=?tfex&Hx_Wos957AeW~}o!b@>ehB0<d2(5946phd?!P0t?Yfg>qJ?yAzkf{`AB!;BWZOG73DuIT}TxYd=HupW)jZVAgWuJ-c"
    "NEs~NzUdFM8F5<HB&kFZwuoQd*EnqlPDU+4cr8~;hrmxN?Z$}GxLQORX#X~n1oD_eh0Ar8UxkIpT@S%eQ~2Cd5gpd(KZJ}cWt8^S"
    "wkhk%gJLO;LVZs<B_zRTjQkukFE}b`{&B`UYdLCHr?>iHiKa0QFrfA)cjj_mz3Uk&qfom!5adF=V;Rtaa~fM4S%+!uihD;W$RoTv"
    "TgZ1EV(GKttOHCn23^+Xt@^7W2a<;p<Z1z!$(0?-g}FO#r+;27=l07tBsuM<8ggWnM)}QmlGuRI#+oHQ_VOpyy9j9FP8{2Wp5#D)"
    "n^|4UzNUpzYeg_-<3GJlULy1jZe=k)%1~Tf74);n-C;@nF&E*xO(wqRq7i68uv=Tvr!I#`kQvk7(LU$U#EyYrU(00^0d(D#x-rC{"
    "I77B?XHWDqBbbZ7cZlioEP1H=H~<n`pI2@k;cX-<EBoW1`cPkXkK&VDet)9M;alY=suf=zHmJyv$)?ac$L+U|$Wemo%q^ti&50#8"
    "@e&6bv3QQt8lK9DmGb6sPcEUzt~cMgy%Y@51HWE8kaD@gbrht`Z6Os`3layg&tJK&Uyob7_>fDAtX5@P^sNp0V9b%5qaw7lN^v!K"
    "bTrBE8*Rkl9K-{ua3QUHPtPwuJE031Oa*bJd6?kCeCP6`ybA|LBAt=1HQPi#2tITV*;f>ztB*ctp0`RI=1lV9FZ>77`Keed;F!N{"
    "gY*{nkIoCO@E&(YAM&ilmm=@xm+MdZo4*qw&+Nppn4=!ns9k1@@Q%PTYdz5bNDy8{%P1S4a?_`yvn?``HXkT)MGveEkpPk&mE77V"
    "r(RX*|M@iKz<~fiz*C6vkKBq-2kMzR5K9##oD*)YMC<l)A5KhE_9+B8frDX!6nIFxv_HcY9&rBH=w=IDJQD4u^@9=#cxOQgzmu;1"
    "_&J0~aUizVSIfAyz_hRF+b~*loL)TYOe%~lapSrnDkCpO`Oc+eCSNBOyQsWUzIF@06St+h^`3Z|PDwUIOv6zk0#B9Pe9CALeo45F"
    "HO<X$i%WO-Get#B0b@o}DTpQ*n4_H7B6u>X_{6=mb!+$B1_)1IRXPnPU&|25g9<iax<*-MI3xKMKUKQ5cSj@@4HHKa)Qtm@1e>7*"
    "L&LPoRl?_O^4+SnU`K9~ckAZA@AD15z22^OgEo?^EMvVV#&{60Qn4qh%(qeK@)DUt?ssQEPx2OS`15^S0)1^e{99Gyis?o~=7?N&"
    "tLu5M?D$bEkL-!1eV}rjJZf)Gu~e%87!Qg$L=O6t&uw6%2D-YWd+Z;U05~h6`*Qc+dlOd;b6vZ^%P|_CG;ESo?hYzNZDhKm=8hkD"
    "OfXk{e=31D(2L)jYH+BYI<A@IZ0p?KkpFMH__-zn!Z<)Z8CH}T+RNaIwKuR4EX$>*WS}(Rg~GfpQT{r$PfCCD{FUIF^}lFdX-BU4"
    "`rSVGTBlI0^>`W#1&ih^{O@1ynjyEz%a{2Tk`nV$NFM1(yW6aZ=YEuOMK?Ag*`V=Yc^XHFz=HGs-Tnm#2xYi$FTYvv-ERr1lzC~Z"
    "m~g@oYeDu%+MC<9<S@DFsnBH29Y2vF+A82_2H;$`Z1#43XGk<Kp1Z`$B1%t(fZ~)_L)XWB76<b5a|{N~n}59F_~Obf@A?PY`{*j0"
    "Gv1_G0?jw!iT@unf9}lw2D1p(YD}P?Yuc6!wooiwkNIuj8U4?a^<3u6B66Wo@n&o(J@y!2ySqW3D=yKiDkp?Q5r)*sv_V~gTn5?c"
    "LlCS#KQ0r^Ug@5Y=xbyG`DZ^Cl`)Y%B3&?<gAk9{42Pzc2nzi$Z}QGL@jWcURtq!oCvqb(d^XRP?A0c`e1;Cz65NV``~7Q^vDKI6"
    "TZ1*_z6e|_T$e4`5DW#yo>h*Xa?fA|Z8I1`)}vx;5c8+CnEK4y3SGGi3~~er#x;#PRu#Otb>5BpLGp*2h?}&4r^C=x04reDi}YlI"
    "tOcUxSmtoeT4@qf$v#2K62clJ>df6{^2VWsi}_9}xe_^h$I2^KjH1|FEYP%`&!wJmU!^nXB)A-e;ot(*{b$ZKjb^RqKWi>JOdr`r"
    "&)P;OWgyGm3Tu-J04h|f0mX$f5(!%ITAAS&5Az@`WP0o-w5O0@gJ^{I&FIJ0@Ot=}5Q*@WjX`pcBl`K#&xqyayWacx7pK7oQ#P3S"
    "4v<Wrnfbhf+7&07;dr%bNDd{OhzHg9B9qU;dh|#B>&ldsR4A+#Xg%l!-Dz&Gh-l;vi3;@7FP6AgR<7)^iVJIseRQ$al)`U|a~PNs"
    "{`g3N7*`+8_5$ng&(_LpxGMNW#IeU`*_x0b|H##Kd~8!^sr|jKg`s7pQ*qg~>SH;qlH9BdWD@)yY!pdgAHw4+8C^a3CtLfY7gshc"
    "lQcb$OnG`RsjE*D1vQ{=y^6>#Ac99#N^Dp$EU>eX3A^}kAMfXO<I^1IsS0rs7jZ{ED<g-Vio{?ORRuINj>?p7;_*(hS3e*QB}h83"
    "JaNuLfAn4``I?`l$5KVTNc%p^$}amhX5GbP`HcM6;lGdbWyFzG>(aPA<f#!YXpI=0aJ0u$$j)0fKBUt954qx+?mubnJ8Rt0EGBX<"
    "D^SbJ=bn9|1%6Q)otmumSHCA}JJ`HiRd5gnLf>QKrQHdWU?@=|VzDLa5>bZ1?m~volw#wt6GEn*Hy?<XPS}wBRZ8vDqUc1;vX0jc"
    "0{w?CD>zrns{-`vzcRw5eQNH|yl@(~+?6iG1V1t)uqy}#!`ywUN`IipHBd~VfEbhe(W_0toVP<)A*Jn5qsV9$B$`(sMY4~}*s59h"
    "t!q8RK>56{1aBJsu6?4%+MV@lNg{p}=2!{%AigE!c?9;MXEn{yr0A+~5Q>ju6<TSM)F&FudDpsMwl4;^wcY3RnMgCtyJ`}fN*JzE"
    "E41(n(xnk@TYS3NE&R?X>sM&Z%wb0^a7b@FK3RxZtejQ0q2h~(ybMIe4TQSF>$JUdE#oUhAlh>5lW=7^RRv$#nhu@w-CKtJaQ)#U"
    ">29tlc4bnaF8O3In)l9*R!pU^;o~O`9WuPw{;91DZh-VWH5(wN8~p|`KdBQyj!fXZ!(uR-es6snAJ@~78d6&j8d+@@)jQ?|2(kr1"
    "HY5E-A=f9jK}oV&R?Tw7BHnwp=EPy}@+WqMnhx)&Sr7>_48SE^1O7Oyzs-|t!}<(_D!u%NUT`$RGw{reyu5LT%TnPa1|}w&OAu&^"
    "U4sF9nh9pDXBE$HN^yY}Vo;R7=kYW>qbDkJ@@lEfhC~H~9{~6tgmeHxxr{GmZIb$eU~|I1!mNPaQ||?rD<Wc1=yrNIaImM4_SG}T"
    "=e{<n1587fU}kg)sGsJ<c~RIra^%>i&5hmmJ5X`1$5Ts@u8r5lw7c}n`|sY%NBIIa)kCoPmDOsWQUdL(K<#+_l+8%lgo}|mYVO?d"
    "9YdDh1^2erd}2N!92Wqk0Stm_m7`Zphv<;jY5hk2W0hCzShu>OJnivwhYDHt{;gcq%v4?fqDkAg=$Wy@w5Tr;3+mcbN20%L4&J8p"
    "$^xICgV#wo!RTmdhNFg5nnH50<JeD=sZ}JjOYgcrQ+nJO5mU(UV;qFNo699j%pOd>#$OL<i$Yl6Yk5k#I1i}h&ikP0PBgqbK9k*J"
    ">ZvePpc6*<RGDcyS$=MJtg(#`Z1=VV=zMeA;6J|v3N;kphc4U_n9YdYE`A{V*}o+d?E{Lz=+{m5ew)FD?bq5cKeigQo9CDGFF_{r"
    "$NHkk#{{%;y^GcisY!N*Jv2J}+x+KWB>%&`zDomE24M|9ZmqUOyZRC_8t5oukrpQP%>#mMcmfzfb6<^WK4#k__7%Jgbdj_qUa#a&"
    ";B}S?E-9l9;VA182`(y8A(OWg)Twr&G~#!d>#uGKmUYg$o>+^GlKJQKBW}y~OS|ZAjw~FU?VB@DR;UPwL%2aF%IExe=Q4CpxcGd6"
    "#XohdNu=35*+sDnzsO%)DydH2YiMqhX!NNtW`+MeWfHS#ZL`Uyd;HBkgmWA>TVhrrvM*B?hJJ%4z!pIAcN4|~n+FT?b&B)`hQq7R"
    "+8Hf5T_ptUBO*R|Rj>WFvgno*^{8vDoAn~(vqv)p%-)8vZ*?mLb$SdJH#J|^&!#&(qcxBnz8}b(__!K-DjsbUArMn&?i*?PByWkG"
    "h2VL+n{j;DA$YeRAxPIAW1>9bH#acb=`LX^KF4ro{+LK}-bJDdEzRDDhG16A)EpuZUF#-h)bBZY>scW~(WZy`>tWHrj%@kW#-{vQ"
    "HAkgzVVWX%sKe?NG~KqSwiq2^<Y6g1w|A<QKU%%*_Z`ZndHYSsUC`7HC}7AQ@B-I6(hyZRXPw4_(YbdmUauPm_<&Ul;AJ!@mi!!g"
    "I@~OJli*=7P;xkCr48nGot)!y)JHk*fUKn&bZ~s(vFWCOOnH7@k@RU2r(3QN_TsfbnUi9_hn&<a6?hz@q|+R|vq1gK@!9o2p`7WD"
    "Bnx{i?ZHypic%h4g_e3RPD#-sK5+Pw-5x2Z0^VzyW`9xvJ6Zi{AW;*NnQ~;qGuw(ffIh7}cE$&hc6y_`Yl2*)fTy?m#r}RVan9Ht"
    "s1~{e{2$Y9a<eM!HU?=d#Why=ba=h>0%)meF*6dy62&J!(1n|~3*(V$UfE;4&W_s!DlOxDjpqN>btViAa?Ltj+~20yl~ZCTzl4*D"
    "`JJoaf9lgcY^pvOcDs)Q`$>23gG%24@<Pp{9zhCqM{!sTCsW~QmIn-^U<k3V?X?$kF!oip>5NGNuz!>fA_Pb7T2H;KXU!#9PtJp_"
    "u5I#^;O&;zd!O@jLVtpDsCvY{O#(qej$DH|y#M2LzcXL^;A(rD=ds8pn*Ge3nf!|@x}Tp7qm?Suz^B=#piVnHX!u0AmHw2ei*^)O"
    ")B&VjGN8Ms;EQpOJ_-xg;!y41J%CpDgl7#e4zLT{lQ1m^9<!_7)Oo|mSS1M(waK~iFKEt^^c@|`A&J(*NIqdEQy)~HezX#nz3bRF"
    "aUR=jJlnqXesm`VNuJ$C2KPL1VZ%Vt`urv{?I;>BE~LG5YI!~tq$|2&XRH<30_7vPtAolg|EpVKM^aEZ38M=<Jx%s0LD!}Cd8RhU"
    "9@F2~r93zM%3J}#z)?;huM_<?RI-nFNSuSqq8<q-ET;c02yS#Zpf^(t!OEB@OeHYhYf)wm(~Yo}s#iSMZrdx<8nU;r*Jg&y?n4-="
    "nPfl2;b6SHuide86F8(`_%jRO3I?52<ho$di;h;`6+;&>{&k&IRLLzh;;Uom6NsGN$^d0!xks;yl}fSRWridY{_0NJ_?j4s2hUyk"
    "RV59XPdK`V0g1T;9?Fja6K5|LsK=_^hTV7MxW}Y>z)eK(@HF38#eHFuC@(6EIj<3Z85x{_grct^76j{|Jum}2$?ESPgtao42<(ZC"
    "B00AZX3r|;3-0|FQQj#~NO7?(wY1W;Rr|M|Zd<4!?vOwiaF#?KS8!*5Md=~AEtu8;VXd}->y!vo$s6DHqqx;hS2}U*vxccgoOq4#"
    "qmtiWcBf_KIUIT!$2uZU9&!mhj`k9!d$#vC-N~Bq2>8Bgxi|4R(o1AaEQfgB`v^pvD^5O%dX{sb)Bkw?!rHr*k<E?)k%E!G(5+p="
    "YkJ$Us0?R)i$(9qhnKlKZOa0hSe1l%D@h)QP}0ZjD-d27-);QsP?fT#>8KzbWyNk!uRK5ce6I*yUhrs6ksV?(<oVog4}@%&ixQJm"
    "Zn)J04u~5ws`k@`vZD1d(cgNg>g{*zfu%%0O&g9kpWJ&M;iyT|!}s)84ifZ6xJsK@FgO=foEgHm57yx~p);57SN+E~u!)aHNc$W_"
    "0v2=|7I8iO(i6VUTAd`6BzKK-qU<<4#J=l(yh$;H-1ydUj_y1z(fSGWMn`UBl7IR(*PD#t#k*U+(V7d9-lTK?A|RHsKVW|?Sa|H^"
    "0av-NaM(Wd)f@t)*bn0-fkitL0i+8hGa&K+aGOIxM_e9wlyXD`SMTym&HT<ck=s~!2gy;(06cKG*X9Nmyvc2pkt@B@uu)8r3y^;M"
    "JHLCqU`AK#^nCf)jrs2hk9uM|yk@c;LlcMF7H(}scM~hc1QqL?pXFiScV<;?^>Kk~o%V~Mb=_gaIb9+6*YZC6X)%Kauw{}_pw=S^"
    "Q6a~6EK@h8hL_%<Od%fkCn(YWsyU;4-jeA;GYpwF=;7(0T-%W-88NA-Opce<ECcw?cV^RBX`V6DDf&GZDr=vS_6=@{K!wu;WRfde"
    "peNkm%TEwR#a5<&lF2rXb_>784hv}Qy@`chi`4%Njwk=g;4m`%Mce&Kj#iO#O@=kW`!P}rb#%+LX{lC4G#^>cZFm#ew%_TLyN@`U"
    "rsmueLH+#5#$2tuF_{&&3UxVGrZ`9|(&l0!Y>QC}X(srHx;&y=CID>K_%>F!uDsWY&?;b4Ja6;62AipygX>Y9K$G)c0rXVeEKm|+"
    ">LeN?k(<zwS8p}gEONCfs7}yOhtM;*xD<_W=4?q37LRp3{*l)eR+@|H=k(}8OW#~=6WPWKFT_t{<p!9a?#m>#Vo%sfiT3Cvqvg5S"
    "nzyihWel_9KhNsD!$mi5a_FIoY6?w*3fz2kLHj9h){VpcGyDK>T?z*UryjOKZET>cavjDsSdG<@oJLYKZSu#0W#gP>=#eZe>ED&N"
    "SnhRj5l5Wn$D^6NR1V_-qYa-$zD*~eilY{Io5z1?(wG@#1AUa^NAL)pXKsZMJMJJ@NFD1J>uVJKM4Re_coW6;K(*s#j6E4Fi!N=e"
    "`xaAQ>}VY~`3@DQLp!$jkC5?LUhFjNx!HTaa)#`WAee^*=3rMr!GfFHr>#i$=rfBz&Rmt`w0AK|_qP4mbf>iI17SH5UxD3BtyzI!"
    "Z8!_k8DurzqI>hU>E-zd;&N4@1p87<&NM3nCjd}RcX-~54g|g$`?mlXk|(&=gDc(!&4Jv|jNf)UDm{^ol&<V88+cQ1T(L#pxts}O"
    "8%2e>r`pkDnIkgIntlYfzR@&rJvs5qYpu8icFxys*uWc*VX0r+J3cj}bcc|zAI|lnGJzFW?$p05oOs@Res`F41nIMwPBkz_<Y59d"
    "(_ySk5J6>*HAC~NmdlG)cyJe#q&!pqx9-dAooi`IM}@y#nR5pcw9n(;uL1klm63SK70Kqxt!u^rwsZ%>t+lQ2_DxE^>7iwYdf^U("
    "E&#VG6Vvck3weDkfze*3np?H>05{y?wrd_^R5-H_Y6}P<vj^3Eq#D4_jmxFCFQlzD8+sS(5-s3Xo7Liw@n8XwVRW`sSR2O*PUf-o"
    "e!W=ndP2yj@GNLzUjm#)v`$a|T<O*TdUt>(Zm7LRu#!YOSm#-9{{?{60#K_sg|R@eR_6)j>Y<w;lGpNI3Tz^)WdawQG&x(UG}KC("
    "nFRX2)k^}ln}U_RM}Zx#{OIQh&Nig=D^nGkexB-*3^}?Y!^?;@^y`k^)r#vu-|UiLpkGX&XWntG(CJS`s7o7Y4b147I+ULcF+oj5"
    "Owldr8KCZk7(QbM2f)l46k@36wLL!A&xH@M5EeZmwcVD<ZebU3K<o<%^fuXMz5Xc*1E%vJ(}?#PJz6@Aj=dt0C0f${7nK|;d2UDn"
    "?SoS$<c*|2vCeg9w+c*S=~h5og84PdFB!R6_ZqY4;G!wY;ZK?1@RUirvHZ+;vYz)D^B!Yy=4g^VyUeXt$ii(cd#qrFGBJWZME&S@"
    "f6=bb@pa`|+0SJojblp8J9Q)I+mq=L@HKwF1q#Dk>BXarwUmAhZRL(Qmnd6gzCTBLD-z-og35y!Qo{Y*#G-Y#Wd~p-BROtXjDmzG"
    "j#;r?#+L_UaD2=tK*!z)C!e#HrLc0&(Vu~1JV<4CXQ{id8$GI*wCy>h0$u`~TpIF=LgWY(?vNU_r9codB?{Qo?F>!-5hVd)(Mj&#"
    ")*tXdhSV4V3BMzop_q1?`#@vOpb33P=Bj3A5z^U!`Ef=65EY8WH}pofqvUWhPu$8%yA`N}z{Nniyayyy1DT=>YJoRZ>V?|s=q8F&"
    ")$k-ECf@k|)!u}^8}OE2BDB}IWSd<uLylt_F(MSzgIu(q0X2+4?5DX_$d^v^x{tX&m<UgJvnANe-+Qo$0j5?s>+f7Un*+8KtU{~B"
    "26?iVV}a1J79EW5K50^rXXy}+=!ysLUf7WSLt)|2*Zfrp#2(ai@|21it1=B+QAVf%LL$fv;a#CWwhj1VYd28BK2Y-in>vSeU!L1("
    "4){gQFCo*K+-{tz=8S}~`YX)ui`Y7>E`j+JvoPxfTow=u3|0QY=1j@gDN2y{<scj62O20+&%-A3poIJy5c^3>_}DJlgcFoer7(eK"
    "HARy~6=aBLqhso-s(=@0N*2jW`r*_bV~r@^?jxX#uG}+c?h!BaE3TGq5_ncjm^jHRLnepAYVIwj<{|Tm=MMj~ynZz09FtC#?-yqW"
    "2i6z+nIy=+e|O{ej_&cwaChX!I_i8590wr}WUc*_3*GkJrYS9;=;gyWD{M`A^l&+}G68MNbF~a3&q|1IF+0L-<p=KT&Vr@LeXI;3"
    "d0xX;lj)IAnr<5Thm)nPl`GP?Z^P)b+j!I9N%n1r9r=Fy!EzSnUOTHxL98z*!}5IN>;@+FPahUcw5wVqg*zYt1u<}@LF!s1{_*Z+"
    "V(CW?Dul5U0xHLX(S@y!FSi(6j0pQ}X|%~OpjK=XX3G)b4>Gbu;$E8#rfdb-j_J9D3xDtoY`4S1w=iZSU)1#&tV|L_As0ou&C!?g"
    "0?)VnVfz!HjUr?JaitNDTus3kf*v^36d*o3hrusiN>}?$Y<0*#C3hq+Uey#?|G!(wlfCE$MZitc1(<N>sHIUk<WC$SRue!1yCAW{"
    "MSo}*i4wR%3L47Yh5}~|=+jKv;wZkBlWZ%U*#0`}*)Jc#;bM_qnjH<LmRX4w=6#iSv2O~?C{^H{hA$fWK-OEQ!Z<_^sC&X7e1Djz"
    "0VN%D!c{!Md>YR6@`5R<wah4MN$Zj?=7i{z%B<7g$F9Y}V<leT5bCuWDHo?cIEfR#5U*yQhxeiB5P<a{w7+fi;WQ#edaCUTlE;PR"
    "!;^e-1esU9*=Ry3Km`*8wTFCTywR+C;!avEoGyf<FP7$pOX4qO=^^NT6Bi5XKWdT{bkFiDZl{Tf9Zf7-V=THR%*|ubdZclHK$y!~"
    "DwjNP2Tdq+#Oq$rP`W8QMJ|!0i0hX5BR4!oTDymIJzij50@y%YuKOAXlYxxynUtFrz9!%-<$l~VudquoU$XCFEY{QGRtkJ<dYpVD"
    "C|mcQ@J=e_+xX8{P&I$n<-_>W2mZKWda2x~vu(StR%ZfW-OGXuEPD-2r1<~7&fub5%0kqR3@0st$2`iAIG1yeuqWNW6w$;rgaH6Z"
    "((%*uFQ1<1NI^<n(gI-yAI)4<s_%)z;qBp{vOTJtTYk-m%6rE%ezM%-zyU5^j+Qmwq|RXon!DUBw#I)Z8y%|yy8iC=H;${jb-B4x"
    "+nB|7V^8frZP>K5w6^4u9Xl6geo~fMMONonF@R;up$xRZM>lRKf^L9H2r$8lVF6fuvT(a6hOz6=ubUy1R3-4a>Fxg(>s8IgPS^q^"
    "tm1UdJ@&V)#t-x)6Vbd}3(SQ^uJm<72=lm2w4pZ}*5jVwN9o+|;o17a;O*DymyE-7l6u;EmhRdr&J5YLjA+y!cepYz`L{Yp{{PKu"
    "e@N=_q%*&Ki{ufcu2wI#UDv(?B*f{8Vk~=rj^_P+d+w%&AdJr&ANh3UUiRSK6jwXMigjhBfxn)T#E!$xLsr50CVaw~en8?z4LQ%8"
    "S^_tDCVh6QdUf<84Up09XHG>GR$>AMi;;mjK)$A1C9dyOcv(=~`$%yg9t0^yYe6y?32&_~cF<Wb0rH?g)zRr6SrH<0?%Ze1&sWJ!"
    "6{oQZz^CBU1+ji-tM6Zjo`uU-+zKL3A5<F@#(<)fD+4c_;(t71+Qj+z+%qmRS<`*lWG!YhE6kMbhg<jOC~;_)kS=meS<I5zS$>fG"
    "Wxa(MC7gs$Mdeh@jTT&s&^l0eie4t$7l-Qp#@8+;M?^iFh$T%1y)TuWQ2Xq-g*%BABK6?=b!TgX@0_F<pdh4nbQaHrR265V%QEcR"
    "q7E&H;%J=fedP8B9VA!vB4|3GB~Q|4FSpZ%7kxTM)D&(%fwHaeUnmlN#X?>06Ere_`TzMo)F9Pu661_`(Jb9Yxr%Mcbo~{FuYnXJ"
    "<iKCeQYh}#lS=i~cQ|@l)>=d)wXLV=r$zL;l-^mQ7gXjtqrwtGR8E5oRPRKMI~?aVDDI+V{FD}p8Z7#__7B*#S(0q0Dz=YE<a4bb"
    "R`IYIHuoB%HpYp49i6+Y7YD2p%2{H7gbGpvN`n1@USPq(#R@hO?AZ=Mc|o4;@HDpYih^F?R*OIUVe(Qu4WFKCt#a>tyu20<JCFSi"
    "L)SQuO7T92WRG>1NWA9DTx?}!Ee1Z>dnsKVvp_p@^FiGF`Ok|cvj}wFw8gA&Dn!eto`!1Up(A^Tg5YZ_$iUcwnlv~S!U-u4UBYC%"
    "Fm@P3hUNau?d|*^W#{=HrGD_Q=gQVT+@n?VUaSOsn7R!uql!2L2^teL{}Vs~KCUzuay}sC-f08Z;nNz5DP6m`-zeETJztnU89H(N"
    "_0ihaGd|mZWEMkwDIm&ip($B`<Y};G0r3w>F=0E4f_FK=D%*yVNtG$wJzKN?NHFWjO6v1I3)?Ikr;9=!A%C@Y43bW1uf8a|aQ3N&"
    "j;yhZ65ZD-6D)&!qK$8@(T=(bCnV1}->^~C;vWy`jjhOC`mFbNgy-EjcFqnxQE#X}kaP~W0wm3j4JRt!M~iZPUGTKr?TSyMfh!e?"
    "%M)SpzpKc`FB*5^oWzS?7p?8LhJx^~<{H#|XMFhMDCgyPSt&n}l6P7B848^`mQL-u<)E`yZ)Etdkm)S1yjQ9<Rj|vrhhiiwu>d-F"
    "WLl6fI`7>hNnlF$s9bigIE_G)n80mBzjDpgV<08B`S1#UIZT%(@k-cO`z2k<3RKW(lO8q-3}Omlsi5rT>6jwbg06{H2!Q@xGVc|6"
    "aQ3?ofYwup4BZeL0t0J<H@FEfF^+vklosxI*1a*LQ^iIwxi~o!pTPts2n98)PTp#LvRfzhGz6E~XPYt*(?MRHO)LIfLi9xmzdGOZ"
    "zi^tIVYc(tGW1#u!V5F1a?TC=QdEI?*oFcr27S)M1|E)Gm3{ViAQ$Mz&pN3bm$k}y0O{RuVT*}0)}=1?jc2ix@Ow=>dl9GY!^rZg"
    "r2$bGuHzaLX6Ef8?adzcRoA)Vr?F8>F0g`If0SRgQ4-5o3j{?dm~nVTiBr?pcGwvp)b`u!4bgqR7&*Cd1<<O2DB8eDu1lOQN-0V@"
    "h;Z$2c;|O*i0sN8wj>I&3<{Ve&2vm|nWN1O>a(1k8LpI{ACpT5rlB#na6`Z0TrB}wKc#*5aDC3fXR9SBH~n`AcP#EKOHmG+ZjgJs"
    "IFL>K%?+n*ArU_H#(*NpVm~jdxq4TOu_VfR<ad=8U)?>?r_Cl|$xq65HTJe23VGtEjg5%F`;&P|C5TUrOLPHcftFLjoi;<=a}Y?j"
    "piv@JlDp;}#r;@VnqM3epv`tBW@7p$t%YTAet|cT!lR+h!`Wb89Ijvyx5vQH7%WOS_y-}wo3`UU?5o=7)@VoEfo>$P;fOG5!BF8_"
    "FVGd%bl`5~{g?h>eGOaHj&-T`$SR9YuwF<RY>xJyg!`DH<@HSYsA=6BO8>j~OLdX}FKIH6_qHm=vVIS)ICqHB$q@7BT%pAGtux)!"
    "-R3kf9WJjxV$pF60{UrKJ<f0naBo@+U6Z$0fT)?dqzZACCq`9_p}j&xUV(YsD>wx(pOTs|>%0*(g%B+Cf?JeA0Dc2h-ximDzX{f^"
    "u&7#Js4ykI(a)+G!yEF)8vd<{zSe3zqjGAJ#@%hko1+cSCS9@M!#7X*E%;4H8>4pFXpyb#ubQl^0x!ConsJbt6RLtI!WsFe&;Ezk"
    "w+C0>Z%)fXN$m7L+!gEqS(W`zz46r#D<Fi-L-fJ3c{|()+*C_~qrQ<kjN~mW8C6sMb<$&idpnHx#5s^h!$kS(H)mX?m$5^F>5ka-"
    "Pnv~<f<owMd*|iNz{oze5slwp%fZPpyG0+L?G8;N#3Cg$APtNpR0-{!GARw?#^-gzNjj{ykb(##qA7}w1TptYY`34j&!3QykTVBB"
    "dik=*YRbH1#N}N$BG*^r=hIWpAK;OZ30`>Tf$*i&k&z!t1Tw#$9X@xTP^#N$7$>rcYi5PiAa1TWINS9)ZjLu})Mvqm&4EXYDpbJl"
    "4=*~q+8VqXtNy45>7d_>Mp0wONjpd@Q>-{@-3A9Rh!C4c8|}If@?N*izV{}S6}iqM@3)Xkf)bE}MLxc2o$C}zKbnD=-9H`2ymK10"
    "lH%<T>p|Dk@k`OvJ&>%$MmvE*-pe{XX_M509RLYeg(UMbllRp>Y!Y3QQPM?Z@Jhz6(&<O-xxENC5~m&VV5{>>`n4Fijl-mm-W&v^"
    "=p8tai^kRshKiRXLngD`GHxKAFe@?`l>;wB)<NMu9AlcMtuZEB(!*%cE!n6CR=MM!b{{}A`2*25_>U0pxzLn5Tur3eKKs)f91jw5"
    "u6MxW-x{r`&3MNYI&~4c28fA0<1<z>n~XLFJdoK1Y9Ky$gY|_AWsQ=pu+>N$j^^HQR=psE<w@AEorzujX_pK4!XsFBpcR1z^+19N"
    "pl{42NI+7~edSeAn;&<J%Zqc6O9>maBoHbr{Q=wGqPFp$WLG4DM3C;aVZhs{A`d-APn3$G>6~E*Kr%Wi{Lm1wWV@s+^rYX^I?iRX"
    "nu345Iaas>o3WPq#Y8=HJt4awF?2kx$#Gtk)S^p1J3d&?_)Umpfc0p~+^DVmZKMg`5q+Z+&GkJ)<2Ak5Ok`5><IEJAe-3jSL648@"
    "7rQMvLH0Mmw6T0a9mWheR)F)XP<Cq?Z_QB5C#X{}Mo{k|pMrZHm{4O?m*!B^5?=_)+w2m}qS-^hmGb8zdspTeHoK}mT{17>yL;;i"
    "Cm~+pXrIbTb7gY%$I|N6GDrZ$=S>DwkXGI%bknj@$wHB;ABAx8q^#Ba_(b8gn8m%11AdS)jVJ%Hr+(d3cG)xiJ}eBKge?iA&;@k^"
    "c@Z#|s4H;Zu-C``iP~Ncd@Z9ipxGiyqGeb0{TUELi2o$s>;CrHY(aiBmpccP1aF%GO~#E`gr?ZkCl{MKkOl7}`_kOv;>xt!U{oQe"
    "VQ>mlmQ=!ED5?k3g?>&qcZ^`|gVWMqf1VmgOKs0L>mLG!6lINls?$+Kzn}f)Qb6|8!e{%LHt9nzkX>+lZ*GGZus6M98GMSnj<pvd"
    "VIb|kHTg2k+%x=Co}KYBoFR#Wgt4alV07*&(e!-@yFZ#|&Ljh50?tWCS<%FX78y}L-*H!-fI>ih=y;qDaYZ2vd`c<?`CXW%y|s#}"
    "nxLC5t6qgbDU)H=GAPg=Oz@uZwQ1-YR6i+(_R_1c^mNn2@?U2&8I@hJ$<ySbOI5#awv{mcz(!LlLPPEKIGG)Yh2WwdC60TiPd>q;"
    "_J1Wr8E4+0r$0-#_dcb)-KF&NhKE(X3Nsc(>0t#5&xyy+T3SDVqB!S-$b|{(>%ED1X5YG9fZ*lkDvF5&5Z1;~HDRRbmQ9d-w*lg<"
    "Us#F+*|s1QpxM3*sd1h)1lzB;=^C!?XM&&C2Vk47huBoUs^q`;zV8ublhD9tJX71NqclHd#>O=eFT6=J4bmpY42kK}jw8@Ez-G$^"
    "kO01B?mO2_OH4T27hLy9tLW%g5MZhC-&)xn0MO_JzEy%n*6g8&OX`WtvbHI2XlDRBI&_&qv;j?s_C^-bzt})Br6G}PXx?;F)ccBh"
    ")eQEx-@MbURCo=zOI00R&*x>8;~7A}?7VEz?45fC#F;+v(@fC`DZ_{YmZ!C5mg*Gtb{Fe$ABb~1s$(f_mioL5Waz8SPhnhX{UIX0"
    "X((iUfRTou6rTlxPDe)xvk|X8;Z%krx8)RXIZ}oM9g=6r-a98+(K3_RhF@yTga*m^LjzY%x#*Vx+6ADaYQnn&&S1hf)3gl}(T$>c"
    "WZr+LaKf?gXYt6ZW1?JfzcUoJGM=G{*uz8dn*PEm&4<M<Z&IRHc_^SHqr1uWX?S~Ah4iR54FP?YAL@NKXUNP|Z_~J6+Q~ReE<@c2"
    "wG(El?l80IL*p2wq{qT~ArY_epfb+e>}QxJxVce#dshqWCwloCFwY=U0Is|hCA;tf&G7+!HnG!h7FW?|cF|Y?>lSOeOa}~EPdX=C"
    "aVk^+d!ohuzPnWM=i>obAg(I45ru#Gtx4nebl^Meh%~7i$RDp%wP_DShdV^&YRDkpg7;$FH4((PHn%@+=EN!>qW%c1@$fKBag8tU"
    "g+JmqeWN>dY%Z?_Kl74lJy<faz}=^~<`iKzSna1)T2SK|zJ)Uk#IN@}Y^7-{@py9xkHN5~m6ev+(OMTC96pPaH1{7EGmcU^)|KfC"
    "COR;^G54x>w+bWjzU96rTSAJ}Ij^6)$2g0m-K<fwUNmfm(ZZicd^!iJXTtF{y_3>o*<Kn+9Aey-Cjs=aNsjL$U{?Bj7X-CVdu~@>"
    "<tqfA=ibugK^^o<C-?L8Z%V0ZK6C5r)tcdPb_#_T5=}&tYlgy2==l+gEyGB3c=q2p&J>r)w1}#h!E!(X43z*ki0DEYx;jZa8(noQ"
    "gI`8XN!TL`fl$PA4hV~;V9k7|ukOOxA&oX{N2?}B$LGOw;X*dBq5x8t{)%;s7;!(n!Ye9fxQ~taP=)49s0<Ktx$S?=7{>(#<;(>B"
    "V7}Yb1;CR<^wL_pQ`v{N!%}+%aunydIZ-Ye<fGrZa1HyA<4#Po|E4@AO#^<EUl!H2Xy4l>k~VgskbW<s4{gsVZDww}P+=d==}Xrl"
    "ow|yx4$0h-5vaY<NIfhCx1XR9-rm&irq5;1{-&~0#+=?qnimdDL_yK~cVDofqq0;Aa~F}LWjwil2)ijZ7b?G?tcyhzj~knPCe-Z~"
    "oEP9@h;fmf#QtSS=E^Rt-#Yd`nmspSU{qevf_lCHl@R`f%N%)uC40-+ln_5f6YHmHAVuu-H5L@ih)bV)oAhug-=4wIibjnV&=A^X"
    "dW%Vg8C`l~be%fRSWrH^isIL#FC<um6q>Jb&;~y$0MFJ^U?GC)TA2j8bc0#D7yl#60)U~_x?-_;0KqS@4iq%``QLx4x44uM;=cvg"
    ";G_fOmC8)Rkou0n?IVQXMsCy>!4Z`q2|%6~v}-c`;HaV>&0X`}tv?4FK*hlGvWOT7EK7t`pesXik5`VhhTWR(?`(zkI)_#2ngWd9"
    "zlaibgS)9Ig)iop+{oUnYI7*BO?J-`@8+labL<qqMcRY=3{y>-jMNOe{|KGf+TxtXYpN&WM5R_E=M)jt`s;Yj`C07dFpl^Gu8+y7"
    "m|aH8y_aO@Sa{QzwTFg*jtu6D6D?1ij^Kx;q=ru65_rA{VVhv?9cm3jg_~h@Ue)kh34`8oAWXN0`_y*G;Y7xt%O=^w@>tq+j3~<)"
    "!VX$nV^Nbq9Q5sI&T)5Pl%gv6jh=T41h~ShZCf4HZj^d7XspFPf9!EPx0+qX9%>~$s}|r}EKj6pYz7v+6DLtyv;V08Ny^17I|(6i"
    "_aD{b<7(LgEy=4o%D;AOpbh*s8{xY?b4|kh(pj>E%>fDZ>i1ts^ek0?d|I(9yU_J1xck5#h6e=@>?<HiErGaWZa?|uNyJ}U`lT5D"
    "!2(ST0GOCZu)6Q^Si&E9Gnw#5TgkWPEjS97vKmfOYTAX&z~voakaLy(63U=EtQI?O85pT;r@nbzd>4WGO~j7g7$13){j~wy(fn&r"
    "YjG-ek^|w*Bk{GZ=ZdGq`(*;?X02nakN!;UCqs7b1KmoCvwvDhAHyt=dm4yeHda-Q<0>s*0;cLczpml|P~LzbxcO+*5ro=dPkDWS"
    "Uq>dUTH{np?Ekwq^#k=e+yXNLaQ6wDA@KZuuk)dnMIj!IJ*1qZhx0~&H;=CSug1U}-j+GkF+R>)+B1g7@_||4xNPj$ikBZ3gJ#ms"
    "6Tor3{}bvCh4`nARQ36wiCs=)Hg2BAlyEeW!k#IV*sStZk~!0V_CNIOx=NXU6CS3gPrUDpGwC4HA8)Juezjq&S}naXy`0M$1kLYu"
    "OzGg!{*6@2y>8Q2dapF;UhieA)t(=}F-Pr4w?I|02v9gBk~3&<;eyQYb7kyCYWG)Ro0NPF@F1*Fisi^6k7iVyftY7om_c`6G(#-L"
    "y{?I9AVplefRJ7=XM+NPT9Enddr;_b@)+LQ-W`d1milVM2?kLrUoCl>{ik5yK?}cXha{rgESPT^K#Kkhsd>Z#>$(J-D2>5J3XhDT"
    "0Y?|jXDz9{Z|-tJuXX;Ww#sj-dE^!oljCj~vIBbK71Gam7mu7p8Vbjis-mA`Rr-&90j(u-qWNI=gt=9W?MNkbSmFKP!zOmXieea-"
    "lO>hu5{8LKhxaMeTDhWp9u8w>r9o!$lK0--CL<zs=d^hpT}Z7mwD)A!d{3=@drTkh(p&5nGdOyS%eaEDVE^;EzN077?~xvv7e>)q"
    "oxob(1bWXlMo?}!i4?>?!3VcXa=!_fd<@j)4SaD_4NJ}h8(GfuOf_;;S08oIanAFy0~><c%@x+tT@5k6sOh|#{<)Uza6+dNPmx93"
    "Rv@Hlxl|Koy}e`9TGBdi$?Iuf`xVzoJPy)A%<!_HdeXGq%~dLcYpq<`9qJ_<xjQzu(vJB?koSQKq~PMSP-(8;5lPz`dKvs2<2{=a"
    "qC^?qNUd53#7oNmV+r8!Dm@mv<xB=@o|9OAX7fpAq2?yF0e+1bbEFS(>nb16M*8!Wx=H&P-=46|=kG!;SP8HEd*=FB<p=f*5NbnF"
    "Jpk@zoI^O;nh+9!L__m@igm%L0Fx%)#UA~vqc_t016<{Xr)oY_8zJPlOiROy=`J>GK=$9>Qd!HVyU%^=W1x)~s#gh(Uo4f+KzEPF"
    "G<IbU&F>O800000_-Gv6JWFuD00Fgw0>P~Xj-InFvBYQl0ssI200dcD"
)


@lru_cache(maxsize=1)
def _lexicon():
    vocab = lzma.decompress(base64.b85decode(_VOCAB_B85)).decode("utf8").split("\n")
    cjk_idx = np.frombuffer(lzma.decompress(base64.b85decode(_CJK_B85)), dtype="<u2")
    poly_raw = lzma.decompress(base64.b85decode(_POLY_B85)).decode("utf8")
    poly = {}
    for line in poly_raw.split("\n"):
        if "\t" in line:
            k, v = line.split("\t", 1)
            poly[k] = v.split(" ")
    return vocab, cjk_idx, poly


def _normalize_pinyin_token(raw: str) -> tuple[str, int]:
    """Normalize toned pinyin (diacritic or trailing digit) into (plain_syllable_with_ü, tone 1..5)."""
    s = unicodedata.normalize("NFC", raw.strip().lower()).replace("u:", "ü").replace("v", "ü")
    tone = 5
    chars = []
    for ch in s:
        if ch in _TONE_MARKS:
            base, t = _TONE_MARKS[ch]
            chars.append(base)
            tone = t
        elif ch in "\u0304\u0301\u030c\u0300":
            tone = "\u0304\u0301\u030c\u0300".index(ch) + 1
        elif ch in "12345":
            tone = int(ch)
        elif ch.isalpha() or ch == "ü":
            chars.append(ch)
    return "".join(chars), tone


def parse_syllable(raw_pinyin: str, char: str = "") -> dict:
    """Decompose a Mandarin pinyin syllable into phonological (initial, medial, nucleus, coda, tone)."""
    plain, tone = _normalize_pinyin_token(raw_pinyin)
    if not plain:
        return {
            "char": char, "pinyin": raw_pinyin, "plain": "", "initial": "",
            "medial": "", "nucleus": "schwa", "coda": "", "final": "", "tone": 5, "is_pause": True,
        }

    # Special standalone nasal / erhotic syllables
    if plain in ("er", "r"):
        return {
            "char": char, "pinyin": raw_pinyin, "plain": "er", "initial": "",
            "medial": "", "nucleus": "er", "coda": "", "final": "er", "tone": tone, "is_pause": False,
        }
    if plain in ("m", "hm", "hng", "n", "ng"):
        nuc = ("m_syllabic" if "m" in plain else "ng_syllabic" if plain.endswith("ng") else "n_syllabic")
        return {
            "char": char, "pinyin": raw_pinyin, "plain": plain, "initial": "h" if plain.startswith("h") else "",
            "medial": "", "nucleus": nuc, "coda": "", "final": plain, "tone": tone, "is_pause": False,
        }

    initial = ""
    rest = plain

    # Zero-initial orthography restoration (y-, w-)
    if plain.startswith("yu"):
        # yu, yuan, yue, yun -> underlying high-front rounded ü!
        rest = "ü" + plain[2:]
    elif plain.startswith("yi"):
        rest = plain[1:]  # yi -> i, yin -> in, ying -> ing
    elif plain.startswith("y"):
        rest = "i" + plain[1:]  # ya -> ia, yao -> iao, yan -> ian, yang -> iang, ye -> ie, you -> iou, yong -> iong
    elif plain.startswith("wu"):
        rest = plain[1:]  # wu -> u
    elif plain.startswith("w"):
        rest = "u" + plain[1:]  # wa -> ua, wo -> uo, wai -> uai, wei -> uei, wan -> uan, wen -> uen, wang -> uang, weng -> ueng
    else:
        for ini in _INITIALS:
            if plain.startswith(ini):
                initial = ini
                rest = plain[len(ini):]
                break

    # After alveolo-palatals j, q, x, orthographic 'u' is always phonological 'ü'
    if initial in ("j", "q", "x") and rest.startswith("u"):
        rest = "ü" + rest[1:]

    # Erhua suffix (e.g. dianr -> dian + r)
    erhua = False
    if len(rest) > 1 and rest.endswith("r") and rest != "er":
        rest = rest[:-1]
        erhua = True

    # Restore abbreviated Pinyin finals to full phonological medial + nucleus + coda
    if rest == "iu":
        rest = "iou"
    elif rest == "ui":
        rest = "uei"
    elif rest == "un":
        rest = "uen"

    # Identify apical vowels (-ɿ after z/c/s, -ʅ after zh/ch/sh/r)
    if rest == "i" and initial in ("z", "c", "s"):
        return {
            "char": char, "pinyin": raw_pinyin, "plain": plain, "initial": initial,
            "medial": "", "nucleus": "apical_dental", "coda": "r" if erhua else "",
            "final": "apical_dental", "tone": tone, "is_pause": False,
        }
    if rest == "i" and initial in ("zh", "ch", "sh", "r"):
        return {
            "char": char, "pinyin": raw_pinyin, "plain": plain, "initial": initial,
            "medial": "", "nucleus": "apical_retroflex", "coda": "r" if erhua else "",
            "final": "apical_retroflex", "tone": tone, "is_pause": False,
        }

    # Split rest into medial (i, u, ü), nucleus, and coda (i, u, o, n, ng)
    medial = ""
    body = rest
    if body.startswith(("i", "u", "ü")) and len(body) > 1 and body not in ("in", "ing", "un", "ün"):
        # e.g. ia, iao, ian, iang, ie, iou, iong, ua, uo, uai, uei, uan, uang, ueng, üe, üan
        if not (body in ("ou", "ei", "ai", "ao", "an", "ang", "en", "eng", "ong")):
            medial = body[0]
            body = body[1:]

    coda = ""
    if body.endswith("ng"):
        coda = "ng"
        nuc_raw = body[:-2]
    elif body.endswith("n"):
        coda = "n"
        nuc_raw = body[:-1]
    elif body in ("ai", "ei"):
        coda = "i"
        nuc_raw = body[0]
    elif body in ("ao", "ou"):
        coda = "u"
        nuc_raw = body[0]
    else:
        nuc_raw = body

    # Map vowel nucleus to exact phonetic quality
    if nuc_raw == "a":
        nucleus = "eh_front" if medial in ("i", "ü") and coda == "n" else "a"
    elif nuc_raw == "ê":
        nucleus = "eh_front"
    elif nuc_raw == "o":
        nucleus = "o" if coda != "ng" else "u_back"  # ong/iong has back rounded [ʊ] nucleus
    elif nuc_raw == "e":
        if medial in ("i", "ü"):
            nucleus = "eh_front"  # ie, üe -> [ɛ]
        elif coda in ("i",):
            nucleus = "eh_mid"    # ei, uei -> [e]
        elif coda in ("n", "ng"):
            nucleus = "schwa"     # en, eng, uen -> [ə]
        elif tone == 5 and plain in ("de", "le", "ne", "me", "zhe", "ge"):
            nucleus = "schwa"
        else:
            nucleus = "e_back"    # standalone e -> [ɤ]
    elif nuc_raw == "i" or (nuc_raw == "" and medial == "i"):
        nucleus = "i"
        if nuc_raw == "i" and medial == "i":
            medial = ""
    elif nuc_raw == "u" or (nuc_raw == "" and medial == "u"):
        nucleus = "u"
        if nuc_raw == "u" and medial == "u":
            medial = ""
    elif nuc_raw == "ü" or (nuc_raw == "" and medial == "ü"):
        nucleus = "ü"
        if nuc_raw == "ü" and medial == "ü":
            medial = ""
    else:
        nucleus = "schwa"

    return {
        "char": char,
        "pinyin": raw_pinyin,
        "plain": plain,
        "initial": initial,
        "medial": medial,
        "nucleus": nucleus,
        "coda": "r" if erhua else coda,
        "final": rest,
        "tone": tone,
        "is_pause": False,
    }


def _apply_tone_sandhi(items: list[dict]) -> list[dict]:
    """Apply standard Mandarin Tone-3 sandhi and 一/不 sandhi across non-pause runs."""
    n = len(items)
    for i in range(n - 1):
        cur, nxt = items[i], items[i + 1]
        if cur["is_pause"] or nxt["is_pause"]:
            continue
        if cur["char"] == "不" and nxt["tone"] == 4:
            cur["tone"] = 2
        elif cur["char"] == "一" and cur["tone"] == 1:
            cur["tone"] = 2 if nxt["tone"] == 4 else (4 if nxt["tone"] in (1, 2, 3) else 1)
        elif cur["tone"] == 3 and nxt["tone"] == 3:
            cur["tone"] = 2
    return items


def text_to_pinyin(text: str) -> list[dict]:
    """Convert Mandarin text (and/or inline pinyin tokens) into parsed syllable + pause schedule."""
    if not text or not text.strip():
        return []
    vocab, cjk_idx, poly = _lexicon()
    items: list[dict] = []
    i = 0
    n = len(text)
    latin_re = re.compile(r"(?:[uU]:|[A-Za-züÜêÊếềāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńňǹḿ\u0300-\u036f])+[1-5]?")

    while i < n:
        ch = text[i]
        if ch in _PAUSE_CHARS:
            if not items or not items[-1]["is_pause"]:
                items.append({
                    "char": ch, "pinyin": "", "plain": "", "initial": "", "medial": "",
                    "nucleus": "pause", "coda": "", "final": "", "tone": 5,
                    "is_pause": True, "pause_frames": _PAUSE_CHARS[ch],
                })
            else:
                items[-1]["pause_frames"] = max(items[-1].get("pause_frames", 4), _PAUSE_CHARS[ch])
            i += 1
            continue

        code = ord(ch)
        if ch == "〇":
            items.append(parse_syllable("líng", ch))
            i += 1
            continue

        if _CJK_START <= code <= _CJK_END:
            matched = False
            for span in (4, 3, 2):
                if i + span <= n:
                    sub = text[i:i + span]
                    if sub in poly:
                        for c_sub, py_sub in zip(sub, poly[sub]):
                            items.append(parse_syllable(py_sub, c_sub))
                        i += span
                        matched = True
                        break
            if not matched:
                py = vocab[int(cjk_idx[code - _CJK_START])] or "e"
                items.append(parse_syllable(py, ch))
                i += 1
            continue

        m = latin_re.match(text, i)
        if m:
            tok = m.group(0)
            items.append(parse_syllable(tok, tok))
            i = m.end()
            continue

        if ch.isdigit():
            digit_py = {"0": "líng", "1": "yī", "2": "èr", "3": "sān", "4": "sì",
                        "5": "wǔ", "6": "liù", "7": "qī", "8": "bā", "9": "jiǔ"}[ch]
            items.append(parse_syllable(digit_py, ch))
        i += 1

    return _apply_tone_sandhi(items)


@dataclass
class ArticulatoryGesture:
    """Task-dynamic articulatory gesture over 29 oral blendshapes and 4-DOF hydrostat tongue."""
    name: str
    oral_target: np.ndarray      # [29]
    oral_stiffness: np.ndarray   # [29] per-channel stiffness in [0, 1]
    tongue_target: np.ndarray    # [4]  [tongueTipUp, tongueBladeArch, tongueBackRetract, tongueDrop]
    tongue_stiffness: float      # [0, 1] lingual stiffness (low ~0.10 on b/p/m for anticipatory coarticulation)
    bilabial_stiffness: float    # [0, 1] central lip closure / labiodental stiffness
    rounding_stiffness: float    # [0, 1] lip protrusion / rounding stiffness
    phase_center: float          # [0, 1] intra-syllabic center
    phase_width: float           # Gaussian width in syllable-phase units


# Group indices in ORAL_NAMES (FACE[22:51])
_IDX_JAW_FWD = ORAL_INDEX["jawForward"]
_IDX_JAW_OPEN = ORAL_INDEX["jawOpen"]
_IDX_MOUTH_CLOSE = ORAL_INDEX["mouthClose"]
_IDX_DIMPLE = (ORAL_INDEX["mouthDimpleLeft"], ORAL_INDEX["mouthDimpleRight"])
_IDX_FROWN = (ORAL_INDEX["mouthFrownLeft"], ORAL_INDEX["mouthFrownRight"])
_IDX_FUNNEL = ORAL_INDEX["mouthFunnel"]
_IDX_LOWER_DOWN = (ORAL_INDEX["mouthLowerDownLeft"], ORAL_INDEX["mouthLowerDownRight"])
_IDX_PRESS = (ORAL_INDEX["mouthPressLeft"], ORAL_INDEX["mouthPressRight"])
_IDX_PUCKER = ORAL_INDEX["mouthPucker"]
_IDX_ROLL_LOWER = ORAL_INDEX["mouthRollLower"]
_IDX_ROLL_UPPER = ORAL_INDEX["mouthRollUpper"]
_IDX_SHRUG_LOWER = ORAL_INDEX["mouthShrugLower"]
_IDX_SHRUG_UPPER = ORAL_INDEX["mouthShrugUpper"]
_IDX_SMILE = (ORAL_INDEX["mouthSmileLeft"], ORAL_INDEX["mouthSmileRight"])
_IDX_STRETCH = (ORAL_INDEX["mouthStretchLeft"], ORAL_INDEX["mouthStretchRight"])
_IDX_UPPER_UP = (ORAL_INDEX["mouthUpperUpLeft"], ORAL_INDEX["mouthUpperUpRight"])
_IDX_SNEER = (ORAL_INDEX["noseSneerLeft"], ORAL_INDEX["noseSneerRight"])
_GLIDE_LIPS = [_IDX_PUCKER, _IDX_FUNNEL, *_IDX_STRETCH]


def _make_gesture(
    name: str,
    channels: dict[str, float],
    jaw_stiff: float,
    lip_seal_stiff: float,
    round_stiff: float,
    tongue: tuple[float, float, float, float],
    tongue_stiff: float,
    bilabial_stiff: float,
    phase_center: float,
    phase_width: float,
    aperture_stiff: float | None = None,
) -> ArticulatoryGesture:
    target = np.zeros(ORAL_DIM, dtype=np.float32)
    stiff = np.full(ORAL_DIM, 0.15, dtype=np.float32)

    # Assign channel targets
    for k, val in channels.items():
        if k in ORAL_INDEX:
            target[ORAL_INDEX[k]] = val
        elif k == "mouthPress":
            target[_IDX_PRESS[0]] = target[_IDX_PRESS[1]] = val
        elif k == "mouthLowerDown":
            target[_IDX_LOWER_DOWN[0]] = target[_IDX_LOWER_DOWN[1]] = val
        elif k == "mouthUpperUp":
            target[_IDX_UPPER_UP[0]] = target[_IDX_UPPER_UP[1]] = val
        elif k == "mouthStretch":
            target[_IDX_STRETCH[0]] = target[_IDX_STRETCH[1]] = val
        elif k == "mouthSmile":
            target[_IDX_SMILE[0]] = target[_IDX_SMILE[1]] = val

    # Tract-specific stiffness across the 29 oral channels:
    # 1. Jaw aperture tract
    stiff[_IDX_JAW_OPEN] = jaw_stiff
    stiff[_IDX_JAW_FWD] = max(0.25, round_stiff * 0.6)
    # 2. Central bilabial / labiodental closure tract
    for idx in (_IDX_MOUTH_CLOSE, *_IDX_PRESS, _IDX_ROLL_LOWER, _IDX_ROLL_UPPER,
                _IDX_SHRUG_LOWER, _IDX_SHRUG_UPPER, *_IDX_LOWER_DOWN, *_IDX_UPPER_UP):
        stiff[idx] = lip_seal_stiff
    if aperture_stiff is not None:
        stiff[[_IDX_MOUTH_CLOSE, *_IDX_LOWER_DOWN, *_IDX_UPPER_UP]] = aperture_stiff
    # 3. Lip rounding / spread tract
    for idx in (_IDX_FUNNEL, _IDX_PUCKER, *_IDX_STRETCH):
        stiff[idx] = round_stiff
    # 4. Emotional null-space channels (smile, frown, dimple, sneer) keep low articulatory stiffness!
    for idx in (*_IDX_SMILE, *_IDX_FROWN, *_IDX_DIMPLE, *_IDX_SNEER):
        stiff[idx] = 0.05

    return ArticulatoryGesture(
        name=name,
        oral_target=target,
        oral_stiffness=stiff,
        tongue_target=np.asarray(tongue, dtype=np.float32),
        tongue_stiffness=float(tongue_stiff),
        bilabial_stiffness=float(bilabial_stiff),
        rounding_stiffness=float(round_stiff),
        phase_center=float(phase_center),
        phase_width=float(phase_width),
    )


def _hydrostat_constrain(tongue: np.ndarray) -> np.ndarray:
    """Enforce muscular-hydrostat constant-volume coupling on [tipUp, bladeArch, backRetract, drop]."""
    t = np.clip(tongue, 0.0, 1.0).copy()
    elev = np.maximum(t[..., 0], t[..., 1])
    # High coronal/palatal elevation physically limits simultaneous floor drop
    t[..., 3] = np.minimum(t[..., 3], 1.05 - 0.72 * elev).clip(0.0, 1.0)
    # Palatal blade arch and velar dorsum retraction share tongue body mass
    body_sum = t[..., 1] + t[..., 2]
    scale = np.where(body_sum > 1.15, 1.15 / np.maximum(body_sum, 1e-6), 1.0)
    t[..., 1] *= scale
    t[..., 2] *= scale
    return np.clip(t, 0.0, 1.0)


@lru_cache(maxsize=64)
def _initial_gesture(ini: str) -> ArticulatoryGesture | None:
    if not ini:
        return None
    # 1. Bilabials (b, p, m): High labial stiffness (0.95), VERY LOW lingual stiffness (0.10) -> 前瞻协同发音!
    if ini == "b":
        return _make_gesture(
            "b", {"jawOpen": 0.11, "mouthClose": 0.24, "mouthPress": 0.28,
                  "mouthRollLower": 0.16, "mouthRollUpper": 0.15, "mouthShrugLower": 0.10},
            jaw_stiff=0.82, lip_seal_stiff=0.95, round_stiff=0.40,
            tongue=(0.12, 0.15, 0.12, 0.12), tongue_stiff=0.10, bilabial_stiff=0.95,
            phase_center=0.14, phase_width=0.15,
        )
    if ini == "p":
        return _make_gesture(
            "p", {"jawOpen": 0.12, "mouthClose": 0.26, "mouthPress": 0.34,
                  "mouthRollLower": 0.19, "mouthRollUpper": 0.18, "mouthShrugLower": 0.12},
            jaw_stiff=0.85, lip_seal_stiff=0.96, round_stiff=0.45,
            tongue=(0.12, 0.15, 0.12, 0.12), tongue_stiff=0.10, bilabial_stiff=0.96,
            phase_center=0.14, phase_width=0.15,
        )
    if ini == "m":
        return _make_gesture(
            "m", {"jawOpen": 0.12, "mouthClose": 0.25, "mouthPress": 0.24,
                  "mouthRollLower": 0.15, "mouthRollUpper": 0.14, "mouthShrugLower": 0.09},
            jaw_stiff=0.80, lip_seal_stiff=0.95, round_stiff=0.35,
            tongue=(0.12, 0.15, 0.12, 0.12), tongue_stiff=0.10, bilabial_stiff=0.95,
            phase_center=0.15, phase_width=0.17,
        )
    # 2. Labiodental (f): High-stiffness lower-lip tuck toward upper incisors
    if ini == "f":
        return _make_gesture(
            "f", {"jawOpen": 0.10, "mouthClose": 0.08, "mouthRollLower": 0.40,
                  "mouthPress": 0.15, "mouthUpperUp": 0.15, "mouthLowerDown": 0.02},
            jaw_stiff=0.85, lip_seal_stiff=0.92, round_stiff=0.50,
            tongue=(0.15, 0.18, 0.15, 0.15), tongue_stiff=0.15, bilabial_stiff=0.88,
            phase_center=0.16, phase_width=0.16,
        )
    # 3. Alveolars (d, t, n, l): High tongueTipUp (0.80-0.90), narrow jaw, low rounding stiffness
    if ini in ("d", "t", "n", "l"):
        tip = {"d": 0.88, "t": 0.90, "n": 0.86, "l": 0.82}[ini]
        jaw = {"d": 0.15, "t": 0.17, "n": 0.16, "l": 0.20}[ini]
        return _make_gesture(
            ini, {"jawOpen": jaw, "mouthClose": 0.04, "mouthLowerDown": 0.14, "mouthStretch": 0.12},
            jaw_stiff=0.68, lip_seal_stiff=0.35, round_stiff=0.18,
            tongue=(tip, 0.22, 0.08, 0.10), tongue_stiff=0.90, bilabial_stiff=0.05,
            phase_center=0.15, phase_width=0.15,
        )
    # 4. Dental sibilants (z, c, s): High tongueTipUp + incisor approximation (narrow jaw ~0.12-0.14)
    if ini in ("z", "c", "s"):
        return _make_gesture(
            ini, {"jawOpen": 0.12, "mouthClose": 0.04, "mouthStretch": 0.18,
                  "mouthLowerDown": 0.12, "jawForward": 0.07},
            jaw_stiff=0.82, lip_seal_stiff=0.45, round_stiff=0.28,
            tongue=(0.86, 0.20, 0.06, 0.06), tongue_stiff=0.90, bilabial_stiff=0.05,
            phase_center=0.16, phase_width=0.16,
        )
    # 5. Retroflexes (zh, ch, sh, r): Coupled tongueTipUp (0.85) + tongueBladeArch (0.55) + mouthFunnel (0.28)
    if ini in ("zh", "ch", "sh", "r"):
        funnel = 0.30 if ini in ("sh", "ch") else 0.28
        return _make_gesture(
            ini, {"jawOpen": 0.15, "mouthClose": 0.04, "mouthFunnel": funnel,
                  "mouthPucker": 0.18, "jawForward": 0.08, "mouthLowerDown": 0.14},
            jaw_stiff=0.78, lip_seal_stiff=0.45, round_stiff=0.68,
            tongue=(0.85, 0.55, 0.22, 0.08), tongue_stiff=0.90, bilabial_stiff=0.05,
            phase_center=0.16, phase_width=0.16,
        )
    # 6. Alveolo-palatals (j, q, x): High tongueBladeArch (0.88-0.92), laminal palatal constriction
    if ini in ("j", "q", "x"):
        arch = {"j": 0.88, "q": 0.90, "x": 0.92}[ini]
        return _make_gesture(
            ini, {"jawOpen": 0.14, "mouthClose": 0.04, "mouthStretch": 0.20, "mouthLowerDown": 0.14},
            jaw_stiff=0.76, lip_seal_stiff=0.40, round_stiff=0.22,  # low round_stiff lets ju/qu/xu round early!
            tongue=(0.16, arch, 0.06, 0.06), tongue_stiff=0.92, bilabial_stiff=0.05,
            phase_center=0.16, phase_width=0.16,
        )
    # 7. Velars (g, k, h): High tongueBackRetract (0.82-0.88)
    if ini in ("g", "k", "h"):
        retract = {"g": 0.86, "k": 0.88, "h": 0.82}[ini]
        return _make_gesture(
            ini, {"jawOpen": 0.21, "mouthClose": 0.04, "mouthLowerDown": 0.18},
            jaw_stiff=0.60, lip_seal_stiff=0.28, round_stiff=0.18,
            tongue=(0.06, 0.14, retract, 0.20), tongue_stiff=0.88, bilabial_stiff=0.04,
            phase_center=0.15, phase_width=0.15,
        )
    return None


@lru_cache(maxsize=64)
def _vowel_or_coda_gesture(symbol: str, role: str) -> ArticulatoryGesture:
    """Create gesture for medial ('medial'), nucleus ('nucleus'), or coda ('coda')."""
    if role == "medial":
        center, width, scale = 0.34, 0.15, 0.90
    elif role == "nucleus":
        center, width, scale = 0.56, 0.24, 1.00
    else:
        center, width, scale = 0.84, 0.17, 0.92

    # High front unrounded [i]
    if symbol == "i":
        nucleus = role == "nucleus"
        return _make_gesture(
            f"i_{role}",
            {"jawOpen": .25 if nucleus else .16 * scale, "mouthClose": .02 if nucleus else .03,
             "mouthStretch": .36 * scale, "mouthLowerDown": .21 if nucleus else .16 * scale,
             "mouthUpperUp": .10 if nucleus else .08},
            jaw_stiff=.75 if nucleus else .65, lip_seal_stiff=.45, round_stiff=.72,
            tongue=(0.18, 0.90, 0.05, 0.08), tongue_stiff=0.88, bilabial_stiff=0.02,
            phase_center=center, phase_width=width,
        )
    if symbol in ("u", "ü", "u_back"):
        front = symbol == "ü"
        high_nucleus = role == "nucleus" and symbol != "u_back"
        if high_nucleus:
            # Both high vowels keep a small opening. In the Mandarin EMA recordings
            # front-rounded ü advances the lips less than u, including before i in 雨衣.
            channels = {"jawOpen": .105 if front else .115, "mouthClose": .28,
                        "mouthPucker": .34 if front else .84, "mouthFunnel": .16 if front else .15,
                        "mouthStretch": .09 if front else .02, "mouthLowerDown": .05}
        else:
            pucker = {"ü": .70, "u": .72, "u_back": .56}[symbol]
            if role == "medial":
                pucker = .85 if front else .94
            channels = {"jawOpen": (.15 if front else .16) * scale, "mouthClose": .05,
                        "mouthPucker": pucker * scale, "mouthFunnel": (.42 if symbol == "u" else .44) * scale,
                        "mouthStretch": .02, "mouthLowerDown": .10}
        return _make_gesture(
            f"{'ü' if front else 'u'}_{role}", channels,
            jaw_stiff=.72 if front else .70, lip_seal_stiff=.55, round_stiff=.92,
            tongue=(.16, .90, .08, .08) if front else (.06, .10, .86, .12),
            tongue_stiff=.90 if front else .88, bilabial_stiff=.05,
            phase_center=center, phase_width=width, aperture_stiff=.82 if high_nucleus else None,
        )
    # Apical dental vowel -ɿ (资 zī, 次 cī, 思 sī)
    if symbol == "apical_dental":
        return _make_gesture(
            "apical_dental",
            {"jawOpen": 0.14, "mouthClose": 0.04, "mouthStretch": 0.20, "mouthLowerDown": 0.15},
            jaw_stiff=0.76, lip_seal_stiff=0.45, round_stiff=0.62,
            tongue=(0.82, 0.18, 0.08, 0.08), tongue_stiff=0.88, bilabial_stiff=0.03,
            phase_center=center, phase_width=width,
        )
    # Apical retroflex vowel -ʅ (知 zhī, 吃 chī, 诗 shī, 日 rì)
    if symbol == "apical_retroflex":
        return _make_gesture(
            "apical_retroflex",
            {"jawOpen": 0.16, "mouthClose": 0.04, "mouthFunnel": 0.12,
              "mouthPucker": 0.06, "jawForward": 0.07, "mouthLowerDown": 0.16},
            jaw_stiff=0.76, lip_seal_stiff=0.45, round_stiff=0.70,
            tongue=(0.85, 0.55, 0.24, 0.10), tongue_stiff=0.88, bilabial_stiff=0.03,
            phase_center=center, phase_width=width,
        )
    # Open vowel [a] (八 bā, 怕 pà, 妈 mā, 发 fā, ai, ao, an, ang): lower jaw_stiff allows natural fast-speech undershoot
    if symbol == "a":
        return _make_gesture(
            "a",
            {"jawOpen": 0.56, "mouthClose": 0.02, "mouthLowerDown": 0.56,
              "mouthUpperUp": 0.15, "mouthStretch": 0.16, "mouthFunnel": 0.08},
            jaw_stiff=0.40, lip_seal_stiff=0.42, round_stiff=0.42,
            tongue=(0.08, 0.12, 0.34, 0.88), tongue_stiff=0.85, bilabial_stiff=0.01,
            phase_center=center, phase_width=width,
        )
    # Mid-back rounded [o] (波 bō, 我 wǒ, 多 duō)
    if symbol == "o":
        return _make_gesture(
            "o",
            # The jaw opens from the glide while both lips stay projected.
            # Pulling the lower lip down with the jaw exposes the teeth and flattens the vowel.
            {"jawOpen": 0.37, "mouthClose": 0.03, "mouthFunnel": 0.82,
              "mouthPucker": 0.55, "mouthLowerDown": 0.18},
            jaw_stiff=0.64, lip_seal_stiff=0.50, round_stiff=0.86,
            tongue=(0.06, 0.12, 0.78, 0.38), tongue_stiff=0.84, bilabial_stiff=0.03,
            phase_center=center, phase_width=width,
        )
    # Mid-back unrounded [ɤ] (歌 gē, 德 dé, 喝 hē)
    if symbol == "e_back":
        return _make_gesture(
            "e_back",
            {"jawOpen": 0.30, "mouthClose": 0.03, "mouthLowerDown": 0.32,
              "mouthStretch": 0.16, "mouthUpperUp": 0.09},
            jaw_stiff=0.58, lip_seal_stiff=0.42, round_stiff=0.50,
            tongue=(0.08, 0.18, 0.74, 0.34), tongue_stiff=0.82, bilabial_stiff=0.02,
            phase_center=center, phase_width=width,
        )
    # Front-mid [ɛ] / [e] (姐 jiě, 月 yüè, 给 gěi)
    if symbol in ("eh_front", "eh_mid"):
        jaw = 0.32 if symbol == "eh_front" else 0.25
        return _make_gesture(
            symbol,
            {"jawOpen": jaw, "mouthClose": 0.03, "mouthLowerDown": 0.32,
              "mouthStretch": 0.22, "mouthUpperUp": 0.10},
            jaw_stiff=0.58, lip_seal_stiff=0.42, round_stiff=0.55,
            tongue=(0.16, 0.70, 0.10, 0.36), tongue_stiff=0.82, bilabial_stiff=0.02,
            phase_center=center, phase_width=width,
        )
    # Erhotic retroflex vowel/coda (儿 ér / 儿化 -r)
    if symbol in ("er", "r"):
        return _make_gesture(
            symbol,
            {"jawOpen": 0.26 * scale, "mouthClose": 0.03, "mouthFunnel": 0.26 * scale,
              "mouthLowerDown": 0.24 * scale},
            jaw_stiff=0.65, lip_seal_stiff=0.42, round_stiff=0.60,
            tongue=(0.82, 0.58, 0.36, 0.20), tongue_stiff=0.88, bilabial_stiff=0.03,
            phase_center=center, phase_width=width,
        )
    # Alveolar nasal coda -n
    if symbol in ("n", "n_syllabic"):
        return _make_gesture(
            "n_coda" if role == "coda" else symbol,
            {"jawOpen": 0.16, "mouthClose": 0.05, "mouthLowerDown": 0.14},
            jaw_stiff=0.65, lip_seal_stiff=0.35, round_stiff=0.25,
            tongue=(0.86, 0.22, 0.08, 0.10), tongue_stiff=0.88, bilabial_stiff=0.04,
            phase_center=center, phase_width=width,
        )
    # Velar nasal coda -ng
    if symbol in ("ng", "ng_syllabic"):
        return _make_gesture(
            "ng_coda" if role == "coda" else symbol,
            {"jawOpen": 0.20, "mouthClose": 0.04, "mouthLowerDown": 0.18},
            jaw_stiff=0.60, lip_seal_stiff=0.30, round_stiff=0.25,
            tongue=(0.06, 0.14, 0.86, 0.18), tongue_stiff=0.88, bilabial_stiff=0.03,
            phase_center=center, phase_width=width,
        )
    # Syllabic bilabial nasal (呣 m)
    if symbol == "m_syllabic":
        return _make_gesture(
            "m_syllabic",
            {"jawOpen": 0.10, "mouthClose": 0.24, "mouthPress": 0.24, "mouthRollLower": 0.15},
            jaw_stiff=0.80, lip_seal_stiff=0.95, round_stiff=0.40,
            tongue=(0.15, 0.20, 0.20, 0.15), tongue_stiff=0.20, bilabial_stiff=0.95,
            phase_center=0.50, phase_width=0.30,
        )
    # Central schwa [ə] (恩 ēn, 的 de, 了 le)
    return _make_gesture(
        "schwa",
        {"jawOpen": 0.23, "mouthClose": 0.03, "mouthLowerDown": 0.22, "mouthStretch": 0.10},
        jaw_stiff=0.48, lip_seal_stiff=0.34, round_stiff=0.35,
        tongue=(0.14, 0.30, 0.38, 0.28), tongue_stiff=0.65, bilabial_stiff=0.02,
        phase_center=center, phase_width=width,
    )


def syllable_gestures(syl: dict) -> list[ArticulatoryGesture]:
    """Build sub-syllabic biomechanical gesture list with lexical tone prosody scaling."""
    if syl.get("is_pause"):
        return []
    out: list[ArticulatoryGesture] = []
    ini = _initial_gesture(syl["initial"])
    if ini is not None:
        out.append(ini)
    if syl["medial"]:
        out.append(_vowel_or_coda_gesture(syl["medial"], "medial"))
    nuc = _vowel_or_coda_gesture(syl["nucleus"], "nucleus")
    # Open monophthongs (no coda) sustain their vowel posture cleanly across the rhyme [0.40..0.90]
    p_center = 0.60 if not syl["coda"] else nuc.phase_center
    p_width = 0.28 if not syl["coda"] else nuc.phase_width
    if syl["coda"] in ("i", "u"):
        # Leave time to narrow the aperture into the offglide.
        p_center, p_width = 0.48, 0.20
    # Lexical tone prosodic modulation: Tone 4 (high-falling) enhances jaw/lip excursion; Tone 5 (neutral) softens
    tone = syl.get("tone", 1)
    oral = nuc.oral_target.copy()
    o_stiff = nuc.oral_stiffness
    t_tgt = nuc.tongue_target
    t_stiff = nuc.tongue_stiffness
    r_stiff = nuc.rounding_stiffness
    if tone == 4:
        oral[_IDX_JAW_OPEN] = min(0.68, oral[_IDX_JAW_OPEN] * 1.08)
        oral[_IDX_LOWER_DOWN[0]] = min(0.72, oral[_IDX_LOWER_DOWN[0]] * 1.08)
        oral[_IDX_LOWER_DOWN[1]] = min(0.72, oral[_IDX_LOWER_DOWN[1]] * 1.08)
    elif tone == 5:
        oral = oral * 0.72
        o_stiff = o_stiff * 0.78
        t_tgt = t_tgt * 0.80
        t_stiff = t_stiff * 0.78
        r_stiff = r_stiff * 0.78
    nuc = ArticulatoryGesture(
        nuc.name, oral, o_stiff, t_tgt,
        t_stiff, nuc.bilabial_stiffness, r_stiff,
        p_center, p_width,
    )
    out.append(nuc)
    if syl["coda"]:
        out.append(_vowel_or_coda_gesture(syl["coda"], "coda"))
    return out


def infer_audio_only_tract(windows: np.ndarray) -> dict[str, np.ndarray]:
    """Infer continuous 4-DOF tongue & articulatory cues from 11x67 acoustic windows when text is absent."""
    w = windows.reshape(-1, len(OFFSETS), AUDIO_DIM).astype(np.float32)
    center = w[:, CENTER_POS, :]  # [N, 67]
    mel = center[:, :64]
    log_rms = center[:, 64]
    pitch = center[:, 65]
    voicing = center[:, 66]

    # Future lookahead & local dynamics in the 11-frame window
    rms_seq = w[:, :, 64]
    voicing_seq = w[:, :, 66]
    future_rms = rms_seq[:, CENTER_POS + 1:].max(axis=1)
    speech_gate = np.clip((np.maximum(log_rms, future_rms - 0.15) + 0.75) / 0.85, 0.0, 1.0)

    # Spectral band summaries
    low_murmur = mel[:, 1:10].mean(axis=1)       # 60-400 Hz: F1 / nasal / stop voice bar
    f1_open = mel[:, 12:26].mean(axis=1)         # 450-1300 Hz: high F1 open vowel [a]
    f2_back = mel[:, 8:20].mean(axis=1)          # 320-950 Hz: back rounded F1+F2 cluster [u, o]
    f2_retro = mel[:, 24:35].mean(axis=1)        # 1200-2200 Hz: retroflex F3 lowering band
    f2_palatal = mel[:, 33:47].mean(axis=1)      # 2000-3800 Hz: high F2/F3 palatal [i, ü, j, q, x]
    hf_sibilant = mel[:, 48:64].mean(axis=1)     # 3900-7600 Hz: sibilant/fricative energy

    # 1. Coronal / dental / retroflex tip elevation: high-frequency sibilance or rapid consonant burst
    sibilance = np.clip((hf_sibilant - f1_open + 0.35) * 0.85, 0.0, 1.0) * (1.0 - 0.55 * voicing)
    alveolar_burst = np.clip((w[:, CENTER_POS + 1, 64] - log_rms) * 1.2, 0.0, 1.0) * np.clip(hf_sibilant + 0.5, 0.0, 1.0)
    tip_up = np.clip(0.82 * sibilance + 0.42 * alveolar_burst, 0.0, 0.92) * speech_gate

    # 2. Palatal blade arch: voiced high-F2 dominance (i, ü, j, q, x) or retroflex coupling
    palatal_contrast = np.clip((f2_palatal - f2_back + 0.25) * 0.75, 0.0, 1.0) * np.clip(voicing + 0.25, 0.0, 1.0)
    retro_coupling = sibilance * np.clip((f2_retro - f2_palatal + 0.35) * 0.7, 0.0, 1.0)
    blade_arch = np.clip(0.85 * palatal_contrast + 0.45 * retro_coupling, 0.0, 0.92) * speech_gate

    # 3. Velar / back retraction: dark low-frequency dominance with suppressed palatal F2
    dark_back = np.clip((f2_back - f2_palatal - 0.05) * 0.80, 0.0, 1.0) * voicing
    back_retract = np.clip(0.84 * dark_back, 0.0, 0.90) * speech_gate

    # 4. Open-vowel tongue drop: strong F1 open band + loud voiced sonorant peak
    open_sonorant = np.clip((f1_open + 0.35) * 0.55, 0.0, 1.0) * voicing * np.clip((log_rms + 0.3) / 1.1, 0.0, 1.0)
    tongue_drop = np.clip(0.88 * open_sonorant * (1.0 - 0.65 * palatal_contrast), 0.0, 0.90) * speech_gate

    tongue4 = _hydrostat_constrain(np.column_stack([tip_up, blade_arch, back_retract, tongue_drop]))

    # Acoustic bilabial/labiodental dip cue: energy dip flanked by voiced frames with low sibilance
    flank_voiced = 0.5 * (voicing_seq[:, :CENTER_POS].max(axis=1) + voicing_seq[:, CENTER_POS + 1:].max(axis=1))
    rms_dip = np.clip(0.5 * (rms_seq[:, :CENTER_POS].max(axis=1) + rms_seq[:, CENTER_POS + 1:].max(axis=1)) - log_rms, 0.0, 1.2)
    murmur_closure = np.clip((low_murmur - f1_open + 0.25) * 0.7, 0.0, 1.0)
    bilabial_cue = np.clip(rms_dip * flank_voiced * (1.0 - sibilance) * (0.55 + 0.45 * murmur_closure), 0.0, 0.85) * speech_gate

    # Prosodic focus from pitch excursion & energy prominence
    win_rms_mean = rms_seq.mean(axis=1)
    focus = np.clip(0.35 * np.abs(pitch) + 0.35 * np.maximum(0.0, log_rms - win_rms_mean), 0.0, 0.35) * speech_gate

    return {
        "oral_target": np.zeros((len(w), ORAL_DIM), dtype=np.float32),
        "oral_stiffness": np.zeros((len(w), ORAL_DIM), dtype=np.float32),
        "tongue4": tongue4.astype(np.float32),
        "bilabial_stiffness": bilabial_cue.astype(np.float32),
        "labiodental_stiffness": np.zeros(len(w), dtype=np.float32),
        "rounding_stiffness": np.clip(dark_back * 0.65, 0.0, 0.75).astype(np.float32),
        "speech_gate": speech_gate.astype(np.float32),
        "breath": np.zeros(len(w), dtype=np.float32),
        "focus": focus.astype(np.float32),
    }


class PhoneticCoarticulator:
    """Streaming-exact Mandarin gesture aligner & coarticulator operating on 11-frame [-6..+4] windows.

    Processes each frame sequentially from its 11-frame acoustic window, guaranteeing bit-for-bit
    equivalence between arbitrary streaming chunk sizes and single-batch offline execution.
    """

    def __init__(self, text: str = ""):
        self.text = text or ""
        parsed = text_to_pinyin(self.text)
        # Partition syllables into clauses separated by punctuation pauses
        self.syllables: list[dict] = []
        self.gestures: list[list[ArticulatoryGesture]] = []
        self.pause_after: dict[int, int] = {}
        self.clauses: list[str] = []
        self._clause_by_syllable: list[int] = []
        self.last_clause_indices = np.empty(0, dtype=np.int32)
        self.last_syllable_indices = np.empty(0, dtype=np.int32)
        self.last_syllable_phases = np.empty(0, dtype=np.float32)
        clause_chars = []
        for item in parsed:
            if item["is_pause"]:
                if clause_chars:
                    self.clauses.append("".join(clause_chars) + item["char"])
                    clause_chars.clear()
                elif self.clauses:
                    self.clauses[-1] += item["char"]
                if self.syllables:
                    self.pause_after[len(self.syllables) - 1] = item.get("pause_frames", 4)
            else:
                self._clause_by_syllable.append(len(self.clauses))
                clause_chars.append(item["char"])
                self.syllables.append(item)
                self.gestures.append(syllable_gestures(item))
        if clause_chars:
            self.clauses.append("".join(clause_chars))

        model = labial_calibration() if any(s['initial'] in ('b', 'p', 'm') for s in self.syllables) else None
        self.labial_timing = LabialTiming(self.syllables, self._clause_by_syllable, model) if model else None

        # Causal streaming state (updated strictly 1 frame at a time)
        self.syl_idx = 0
        self.f_release = LabiodentalRelease()
        self.f_initials = tuple(i for i, s in enumerate(self.syllables) if s["initial"] == "f")
        self.apical_schedule = ApicalSchedule(self.syllables)
        self.phase = 0.0
        self.started = False
        self.in_pause = True
        self.silence_run = 0
        self.frames_in_syl = 0
        self.syl_rate = 4.3        # syllables / sec (running EMA, normal Mandarin ~4.3 syl/s)
        self.rms_ema = 0.15
        self.prev_tongue = np.zeros(TONGUE_DIM, dtype=np.float32)
        self.frame_offset = 0
        self.stop_anchor = None
        self.timing = None
        self.reentry_pose = None
        self.reentry_frame = -1
        self._air_start = None
        self.initial_air_frames = 0
        self._restart = None
        self._frication_tail = None
        self.last_pulse = -100
        self.pulse_periods = []
        self.pulse_rate = self.syl_rate
        self.fast_speech = 0.

    def _local_tempo(self, sonority, rms, frame):
        """Adapt only after two observed inter-nucleus intervals, using the existing lookahead."""
        c = CENTER_POS
        peak = sonority[c]
        prominence = peak - max(sonority[c-3:c].min(), sonority[c+1:c+4].min())
        period = frame - self.last_pulse
        if period >= 3 and rms > -.72 and peak > sonority[c-1] and peak >= sonority[c+1] and prominence > .22:
            self.last_pulse = frame
            if period > 13:
                self.pulse_periods.clear()
                self.fast_speech = 0.
            else:
                self.pulse_periods = (self.pulse_periods + [period])[-4:]
                if len(self.pulse_periods) >= 2:
                    median = float(np.median(self.pulse_periods))
                    self.pulse_rate = min(8., FPS / median)
                    self.fast_speech = float(np.clip((7. - median) / 2., 0., 1.))
        return self.fast_speech if frame - self.last_pulse <= 13 else 0.

    def _resume_speech(self, window, frame, effort):
        """Keep a pause-time breath out of the text clock. Return True for air only."""
        restart = getattr(self.timing, "restart_index", None)
        if not (restart and self.started and self.in_pause and self.silence_run >= 3):
            return False
        idx = restart(frame, self.silence_run, self.syl_idx, self.pause_after)
        if idx is None:
            self._air_start = None
            return False
        if idx not in self.timing.anchors and idx - 1 in self.pause_after:
            # A breath can exceed the speech energy threshold. Look for a voiced
            # nucleus, a strong attack or frication within the existing lookahead.
            onset = window[CENTER_POS:]
            level, voice = onset[:, 64], onset[:, 66]
            clear = ((level > -.72) & (voice > .56)).any() or level.max() > .48
            hiss = (onset[:, 48:64].mean(axis=1) > .12).any() or effort > .20
            if not clear and not hiss:
                if self._air_start is None:
                    self._air_start = frame
                if frame - self._air_start < .8 * FPS:
                    return True
        self._air_start = None
        if idx != self.syl_idx:
            self.syl_idx = idx
            self.phase = 0.
            self.frames_in_syl = 0
            self.stop_anchor = None
            self.reentry_pose = None
        self._restart = (idx, frame, None)
        return False

    def _release_onset(self, window, frame, effort):
        """A recognition peak in frication may lead the vowel by a whole syllable."""
        if self._restart is None:
            return
        idx, start, released = self._restart
        following = self.timing.anchors.get(idx + 1)
        if frame - start > .4 * FPS or (following is not None and following - frame <= 1.):
            self._restart = None
            return
        if released is None:
            row = window[CENTER_POS]
            initial = self.syllables[idx]["initial"]
            friction = (initial == "f" and effort > .20 and row[66] < .40)
            hiss = (initial in ("s", "z", "c", "sh", "zh", "ch", "j", "q", "x", "h", "t")
                    and row[66] < .33 and row[:16].mean() < .1)
            if friction or hiss:
                self.syl_idx, self.phase, self.frames_in_syl = idx, .18, 1
                return
            released = frame
            self._restart = (idx, start, released)
        age = frame - released
        if age > 3:
            self._restart = None
            return
        # Limit only the leading edge. Ease into the next consonant so that
        # correcting an early peak does not skip its contact altogether.
        limit = .46 + .21 * age
        if self.syl_idx + self.phase > idx + limit:
            self.syl_idx = idx + int(limit)
            self.phase = limit % 1.
            self.frames_in_syl = 1 if limit >= 1. else 3 + age

    def _cross_clause(self, window, frame, expected_frames):
        """Do not count through the dying vowel at the end of a clause."""
        anchors = getattr(self.timing, "anchors", None)
        idx = self.syl_idx
        if not anchors:
            return True
        if idx + 1 in anchors:
            return anchors[idx + 1] - frame <= .30 * FPS
        # Require time for the final vowel, and a new pulse. A finite timeout
        # keeps continuous unpunctuated delivery possible even on flat audio.
        center = anchors.get(idx)
        if center is not None and frame < center + 3.:
            return False
        if self.frames_in_syl < max(8., 1.25 * expected_frames):
            return False
        level = window[CENTER_POS:, 64]
        burst = level[1:].max() - level[0] > .28 and level[1:].max() > -.28
        return ((burst and window[CENTER_POS, 66] > .36)
                or (self.frames_in_syl >= max(20., 2.4 * expected_frames)
                    and level[1:].max() > max(-.28, level[0] - .12)
                    and (center is None or frame - center >= .45 * FPS)))

    def _hold_vowel(self, window, frame, previous_index, flux):
        """A token peak inside frication can precede the vowel by several frames.

        Wait for a new spectral boundary rather than counting syllables through
        a sustained vowel. Never overrule a verified following syllable.
        """
        anchors = getattr(self.timing, "anchors", {})
        c = CENTER_POS
        level, voice = window[c, 64], window[c, 66]
        if self._frication_tail is None:
            j = previous_index
            center = anchors.get(j)
            if (center is None or j + 1 in anchors or j + 1 >= len(self.syllables)
                    or not -1. <= frame - center <= 5.
                    or self.syllables[j]["initial"] not in ("c", "s", "z", "ch", "sh", "zh", "x", "q", "j")
                    or voice < .58 or window[c - 1, 66] > .30
                    or window[c - 2:c, 64].min() < -.55 or window[c, :64].std() < .10
                    or window[c + 1:c + 3, 66].min() < .55):
                return
            self._frication_tail = (j, frame)
        j, start = self._frication_tail
        age = frame - start
        observed = anchors.get(j + 1)
        if (age > .62 * FPS or (observed is not None and observed - frame <= .20 * FPS)
                or (age > 2 and (voice < .46 or flux > .32 or level < window[c-1, 64] - .32))):
            self._frication_tail = None
            return
        # The nucleus follows the hiss. Move into the offglide without
        # anticipating the next lip shape for the duration of a held note.
        self.syl_idx = j
        self.phase = min(.86, .40 + .065 * age)
        self.frames_in_syl = age + 3

    def _stop_contact(self, window, frame, scheduled):
        """Place the b/p contact at a local acoustic closure before the release."""
        idx = self.syl_idx
        current_stop = self.syllables[idx]["initial"] in ("b", "p")
        following = idx + 1
        # The onset of an intervening stop has its own energy minimum.
        # Keep that consonant free until its vowel is reached.
        occupied = current_stop or self.syllables[idx]["initial"] in ("d", "t", "g", "k", "j", "q", "c", "ch", "zh", "z")
        can_anticipate = (following < len(self.syllables) and idx not in self.pause_after
                          and self.syllables[following]["initial"] in ("b", "p")
                          and self.phase >= (.62 if occupied else .28))
        if can_anticipate:
            idx = following
        elif not current_stop:
            return scheduled

        # Attack and release around one audible closure, sampled at 30 Hz.
        profile = (.07, .43, .94, 1., .84, .14)
        bounds = self.timing.stop_window(idx) if self.timing is not None else None
        if bounds is not None and can_anticipate and occupied and not current_stop:
            # A non-labial stop can have its own dip at the preceding
            # recognition peak. Reserve the first 50 ms for that release.
            previous = getattr(self.timing, "anchors", {}).get(self.syl_idx)
            if previous is not None:
                bounds = (max(bounds[0], previous + .05 * FPS), bounds[1])
                # While the preceding vowel is still rising, allow a small
                # preparation. A measured closure below takes precedence.
                c = CENTER_POS
                if window[c, 66] > .8 and window[c, 64] > .35 and window[c+1, 64] >= window[c-1, 64]:
                    scheduled = min(scheduled, .12)
        if bounds is not None and self.stop_anchor is not None and self.stop_anchor[0] == idx:
            if not bounds[0] <= self.stop_anchor[1] <= bounds[1]:
                self.stop_anchor = None

        if self.stop_anchor is None or self.stop_anchor[0] != idx:
            # Finish an existing closure even if the syllable clock reaches its vowel.
            if not can_anticipate and self.phase > .52:
                return scheduled
            energy = window[:, 64]
            pos = CENTER_POS - 1 + int(np.argmin(energy[CENTER_POS-1:CENTER_POS+3]))
            # A low-energy interval flanked by two louder sounds gives independent
            # evidence for the stop. A pause, a vowel or /f/ alone cannot trigger this.
            before = float(max(energy[pos-3:pos]))
            after = float(max(energy[pos+1:]))
            if min(before, after) - float(energy[pos]) < .38 or min(before, after) < -.50:
                # A steep voiced onset can advance the text clock directly
                # to a stop. If the actual dip and recovery are already in
                # view, prepare now and locate the contact on the next tick.
                c = CENTER_POS
                if (scheduled > .35 and window[c, 66] > .7 and energy[c] - energy[c-1] > .32
                        and min(energy[c], energy[c+4]) - energy[c+3] > .38):
                    return profile[0]
                return scheduled
            candidate = frame + pos - CENTER_POS
            # Two consecutive stops require two distinct releases. Do not
            # consume the previous dip a second time from a shifted window.
            if (self.stop_anchor is not None and idx > self.stop_anchor[0]
                    and candidate - self.stop_anchor[1] < 3):
                distance = frame - self.stop_anchor[1]
                return profile[distance + 3] if -3 <= distance <= 2 else 0.
            if bounds is not None and not bounds[0] <= candidate <= bounds[1]:
                return scheduled
            self.stop_anchor = (idx, candidate)

        distance = frame - self.stop_anchor[1]
        return profile[distance + 3] if -3 <= distance <= 2 else 0.


    def _blend_at(self, idx: int, phase: float, rate_undershoot: float, focus: float, *, f_support=1.) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        """Task-dynamic stiffness-weighted coarticulation across (prev, current, next) syllables."""
        oral_num = np.zeros(ORAL_DIM, dtype=np.float32)
        oral_den = np.full(ORAL_DIM, 1e-4, dtype=np.float32)
        oral_stiff_acc = np.zeros(ORAL_DIM, dtype=np.float32)

        tongue_num = np.zeros(TONGUE_DIM, dtype=np.float32)
        tongue_den = 1e-4
        bilabial_acc = 0.0
        labiodental_acc = 0.0
        rounding_acc = 0.0

        # Evaluate overlapping gestures in syllables [idx-1, idx, idx+1]
        for offset in (-1, 0, 1):
            k = idx + offset
            if k < 0 or k >= len(self.gestures):
                continue
            # If a punctuation pause separates syllable k-1 and k, block cross-pause coarticulation!
            if offset == -1 and k in self.pause_after:
                continue
            if offset == 1 and (idx in self.pause_after or
                                (self._frication_tail is not None and self._frication_tail[0] == idx)):
                continue
            for g in self.gestures[k]:
                center = g.phase_center + offset * 1.0
                dist = (phase - center) / max(g.phase_width, 0.08)
                # Asymmetric activation: lingual & rounding gestures have wider anticipatory tail!
                sigma_scale = 1.35 if (center > phase and g.bilabial_stiffness < 0.3) else 1.0
                act = float(np.exp(-0.5 * (dist / sigma_scale) ** 2))
                if g.name == "f":
                    act *= f_support
                # Lips prepare the rounded glide while the tongue can still form the
                # preceding consonant. Let the following vowel take over the lip opening.
                lip_act = act
                glide = g.name in ("u_medial", "ü_medial")
                if glide:
                    lip_center = center - (.15 if self.syllables[k]["initial"] else .26)
                    lip_act = float(np.exp(-.5 * ((phase - lip_center) / .21) ** 2))
                if max(act, lip_act) < 1e-3:
                    continue

                # Lindblom H&H speech-rate undershoot + prosodic focus hyper-articulation:
                # High-stiffness consonant closures (b/p/m/f, stiff~0.95) resist undershoot!
                amp_scale = (1.0 - 0.48 * rate_undershoot * (1.0 - g.oral_stiffness)) * (1.0 + focus * 0.45)
                # Keep mouthClose/mouthPress un-undershot on bilabials
                if g.bilabial_stiffness > 0.7:
                    amp_scale[_IDX_MOUTH_CLOSE] = max(1.0, float(amp_scale[_IDX_MOUTH_CLOSE]))
                    amp_scale[_IDX_PRESS[0]] = max(1.0, float(amp_scale[_IDX_PRESS[0]]))
                    amp_scale[_IDX_PRESS[1]] = max(1.0, float(amp_scale[_IDX_PRESS[1]]))

                w_oral = act * g.oral_stiffness
                if glide:
                    w_oral[_GLIDE_LIPS] = lip_act * g.oral_stiffness[_GLIDE_LIPS]
                oral_num += w_oral * (g.oral_target * amp_scale)
                oral_den += w_oral
                oral_stiff_acc = np.maximum(oral_stiff_acc, w_oral)

                t_scale = (1.0 - 0.30 * rate_undershoot * (1.0 - g.tongue_stiffness)) * (1.0 + focus * 0.25)
                w_tongue = act * g.tongue_stiffness
                tongue_num += w_tongue * np.clip(g.tongue_target * t_scale, 0.0, 1.0)
                tongue_den += w_tongue

                if g.name in ("b", "p", "m", "m_syllabic"):
                    bilabial_acc = max(bilabial_acc, act * g.bilabial_stiffness)
                elif g.name == "f":
                    labiodental_acc = max(labiodental_acc, act * g.bilabial_stiffness)
                protrusion = max(g.oral_target[_IDX_PUCKER], .75 * g.oral_target[_IDX_FUNNEL])
                rounding_acc = max(rounding_acc, lip_act * g.rounding_stiffness * min(1., protrusion / .42))

        oral_target = np.clip(oral_num / oral_den, 0.0, 1.0)
        tongue4 = _hydrostat_constrain(tongue_num / tongue_den)
        return oral_target, np.clip(oral_stiff_acc, 0.0, 1.0), tongue4, bilabial_acc, labiodental_acc, rounding_acc

    def step_windows(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        """Advance coarticulator over [N, 737] or [N, 11, 67] windows."""
        n = len(windows)
        self.last_clause_indices = np.full(n, -1, dtype=np.int32)
        self.last_syllable_indices = np.full(n, -1, dtype=np.int32)
        self.last_syllable_phases = np.zeros(n, dtype=np.float32)
        if n == 0:
            return {
                "oral_target": np.empty((0, ORAL_DIM), dtype=np.float32),
                "oral_stiffness": np.empty((0, ORAL_DIM), dtype=np.float32),
                "tongue4": np.empty((0, TONGUE_DIM), dtype=np.float32),
                "bilabial_stiffness": np.empty(0, dtype=np.float32),
                "labiodental_stiffness": np.empty(0, dtype=np.float32),
                "rounding_stiffness": np.empty(0, dtype=np.float32),
                "speech_gate": np.empty(0, dtype=np.float32),
                "breath": np.empty(0, dtype=np.float32),
                "focus": np.empty(0, dtype=np.float32),
            }

        acoustic = infer_audio_only_tract(windows)
        if not self.syllables:
            # Smooth tongue trajectory causally even in audio-only fallback
            t_out = acoustic["tongue4"].copy()
            for i in range(n):
                self.prev_tongue = 0.32 * self.prev_tongue + 0.68 * t_out[i]
                t_out[i] = self.prev_tongue
            acoustic["tongue4"] = t_out
            return acoustic

        w = windows.reshape(n, len(OFFSETS), AUDIO_DIM).astype(np.float32)
        # Calibration was fitted with the live recognizer's syllable clock.
        # Offline gesture-only callers keep the acoustically anchored stop gesture.
        contact_timing = self.labial_timing if self.timing is not None else None
        if contact_timing is not None:
            contact_timing.begin(n)
        oral_targets = np.zeros((n, ORAL_DIM), dtype=np.float32)
        oral_stiffs = np.zeros((n, ORAL_DIM), dtype=np.float32)
        tongues = np.zeros((n, TONGUE_DIM), dtype=np.float32)
        apical_window = np.zeros(n, dtype=np.float32)
        apical_candidate = np.zeros(n, dtype=bool)
        apical_landmarks = np.zeros((n, SCHEDULE_WIDTH), dtype=np.float32)
        apical_context = np.zeros((n, 4*APICAL_CONTEXTS), dtype=np.float32)
        bilabials = np.zeros(n, dtype=np.float32)
        f_support, labiodentals = labiodental_cues(
            w, CENTER_POS, self.frame_offset, self.f_initials, getattr(self.timing, "anchors", None)
        )
        roundings = np.zeros(n, dtype=np.float32)
        gates = np.zeros(n, dtype=np.float32)
        breath = np.zeros(n, dtype=np.float32)
        focuses = acoustic["focus"]

        num_syl = len(self.syllables)

        for i in range(n):
            win = w[i]
            rms_cur = float(win[CENTER_POS, 64])
            voicing_cur = float(win[CENTER_POS, 66])
            rms_fut = float(win[CENTER_POS + 1:CENTER_POS + 4, 64].max())
            voicing_fut = float(win[CENTER_POS + 1:CENTER_POS + 4, 66].max())
            frame = self.frame_offset + i
            opening_air = frame < self.initial_air_frames

            # Spectral flux at center frame (detects consonant-to-vowel and syllable transitions)
            flux = float(np.mean(np.abs(win[CENTER_POS, :48] - win[CENTER_POS - 1, :48])))
            sonority = win[:, 4:28].mean(axis=1) + .7 * win[:, 64] + .5 * win[:, 66]
            sonorant_prev, sonorant_cur, sonorant_next = sonority[CENTER_POS-1:CENTER_POS+2]
            fast = 0. if opening_air else self._local_tempo(sonority, rms_cur, frame)
            pace = self.syl_rate + fast * max(0., self.pulse_rate - self.syl_rate)

            # Active speech vs pause detection with 3-frame lookahead pre-phonatory anticipation!
            active_now = (rms_cur > -0.55) or (voicing_cur > 0.28 and rms_cur > -0.85)
            upcoming_speech = (rms_fut > -0.42) and (voicing_fut > 0.28 or win[CENTER_POS + 1:CENTER_POS + 4, 48:64].mean() > -0.2)

            if active_now and not opening_air:
                self.rms_ema = 0.92 * self.rms_ema + 0.08 * rms_cur

            if not active_now and not upcoming_speech:
                # A stop can be silent throughout the three-frame pause
                # detector while its vowel is visible at the last tap. Keep
                # only a confirmed closure in progress. Advancing the speech
                # clock here would shift the whole performance, including gaze.
                if (contact_timing is not None and self.started and not self.in_pause
                        and not self.silence_run and self.phase <= .32 and not opening_air
                        and self.syllables[self.syl_idx]["initial"] in ("b", "p")):
                    center = getattr(self.timing, "anchors", {}).get(self.syl_idx)
                    release = win[CENTER_POS + 4]
                    if (center is not None and -.5 <= center - frame <= 4.
                            and release[64] > -.42 and release[66] > .28):
                        hold = self._blend_at(self.syl_idx, self.phase, 0., 0.)[3]
                        contact_timing.observe(i, self.syl_idx, self.phase, self.timing, hold)
                        bilabials[i] = hold
                self._frication_tail = None
                self._restart = None
                self.silence_run += 1
                if self.started and self.silence_run >= 3 and not self.in_pause:
                    self.in_pause = True
                    # Advance syllable cursor across completed syllable / clause boundary
                    if self.phase > 0.35 and self.syl_idx < num_syl - 1:
                        self.syl_idx += 1
                        self.phase = 0.0
                        self.frames_in_syl = 0
                gate = float(np.clip(1.0 - 0.30 * self.silence_run, 0.0, 1.0)) if self.started else 0.0
                gates[i] = gate
                self.prev_tongue *= 0.72
                tongues[i] = self.prev_tongue
                continue

            if opening_air or self._resume_speech(win, frame, labiodentals[i]):
                # Preserve the acoustic jaw and lip response without producing
                # any scripted closure, tip touch, or anticipatory rounding.
                self.silence_run += 1
                gates[i] = float(np.clip((rms_cur + .8) * .34, 0., .35))
                # Soften the attack and decay without carrying a breath into speech.
                level = win[CENTER_POS-1:CENTER_POS+2, 64].mean()
                breath[i] = np.clip((level + .78) / .56, 0., 1.)
                self.prev_tongue *= .72
                tongues[i] = self.prev_tongue
                continue
            previous_index = self.syl_idx
            previous_position = previous_index + self.phase

            # Pre-phonatory consonant posture right before speech burst (upcoming_speech while !active_now)
            if not active_now and upcoming_speech:
                self.started = True
                self.silence_run = 0
                # Hold in consonant onset closure phase (0.08..0.18) right before acoustic vowel onset!
                self.phase = min(max(self.phase, 0.08), 0.18) if self.in_pause else self.phase
                gate = float(np.clip((rms_fut + 0.65) / 0.65, 0.35, 0.95))
            else:
                if self.in_pause:
                    self.in_pause = False
                    self.started = True
                    self.phase = max(self.phase, 0.14)
                    self.frames_in_syl = 1
                else:
                    self.frames_in_syl += 1
                    cur_ini = self.syllables[self.syl_idx]["initial"]
                    voiceless_hold = (
                        cur_ini in ("b", "p", "f", "d", "t", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "z", "c", "s")
                        and voicing_cur < 0.26
                        and self.frames_in_syl <= 5 - 2 * fast
                        and self.phase < 0.32
                    )
                    # Detect consonant dip / syllable boundary when past vowel nucleus (phase >= 0.60)
                    is_valley = (sonorant_cur <= sonorant_prev + 0.02) and (sonorant_next > sonorant_cur + 0.08)
                    high_flux_boundary = (flux > 0.24) and (sonorant_next > sonorant_cur)
                    tone5 = self.syllables[self.syl_idx]["tone"] == 5
                    min_frames = 3 if tone5 else 4
                    punct = self.syl_idx in self.pause_after
                    expected_frames = FPS / pace
                    # A written comma can be spoken through. Prefer an audible boundary
                    # and use a finite hold when the next vowel follows without a dip.
                    continuous = (punct and self.phase >= .86 and active_now and
                                  ((self.frames_in_syl >= (1.25 - .17 * fast) * expected_frames and (is_valley or high_flux_boundary))
                                   or self.frames_in_syl >= (1.7 - .25 * fast) * expected_frames))
                    if continuous:
                        continuous = self._cross_clause(win, frame, expected_frames)
                    if voiceless_hold:
                        # Hold articulators in initial obstruent constriction until glottal voicing starts!
                        self.phase = min(0.24, self.phase + 0.03)
                    elif (
                        self.syl_idx < num_syl - 1
                        and self.frames_in_syl >= min_frames
                        and self.phase >= .60 - .06 * fast
                        and (continuous or (not punct and (is_valley or high_flux_boundary or self.phase >= 0.98)))
                    ):
                        inst_rate = FPS / max(self.frames_in_syl, 2.0)
                        # A timeout in a steady vowel contains no new evidence about rate.
                        if is_valley or high_flux_boundary or np.ptp(win[CENTER_POS-2:CENTER_POS+3, 64]) > .16:
                            self.syl_rate = float(np.clip(.55 * self.syl_rate + .45 * inst_rate, 2.5, 8.5))
                        self.syl_idx += 1
                        self.phase = 0.12 if (is_valley or high_flux_boundary) else 0.06
                        self.frames_in_syl = 1
                    else:
                        # Advance intra-syllable phase at adaptive rate + spectral flux modulation
                        base_step = (pace / FPS) * (1.25 if tone5 else 1.0)
                        flux_mod = float(np.clip(.85 + .09 * fast + .45 * flux, .78, 1.25))
                        # If sitting at punctuation boundary waiting for pause, cap phase at coda (0.94)
                        cap = 0.95 if (self.syl_idx in self.pause_after or self.syl_idx == num_syl - 1) else 1.02
                        self.phase = min(cap, self.phase + base_step * flux_mod)

                self.silence_run = 0
                gate = float(np.clip((rms_cur + 0.75) / 0.75, 0.45, 1.0))

            rate_undershoot = float(np.clip((self.syl_rate - 4.2) / 3.4, 0.0, 1.0))
            if self.timing is not None and active_now:
                observed = self.timing.position(frame, pace)
                predicted = self.syl_idx + self.phase
                if (self.stop_anchor is not None and self.stop_anchor[0] == previous_index
                        and 0 <= frame - self.stop_anchor[1] <= 4 and previous_index not in getattr(self.timing, "anchors", {})
                        and not self.timing.between_word_centers(frame)):
                    # An extrapolation from an earlier word cannot outrun
                    # a directly observed closure in the current syllable.
                    observed = None
                if (observed is not None and self.syl_idx in self.pause_after
                        and self.syl_idx + 1 not in getattr(self.timing, "anchors", {})):
                    observed = min(observed, self.syl_idx + .95)
                if observed is not None and abs(observed - predicted) > .18:
                    # If the speaker repeats a word or adds a sound, the cadence can run
                    # several words ahead. Rejoin the script between two confirmed centers
                    # and ease the lips into that pose without visiting intervening words.
                    ahead_of_stop = (self.syllables[self.syl_idx]["initial"] in ("b", "p", "m")
                                     and self.syl_idx in getattr(self.timing, "anchors", {})
                                     and self.timing.anchors[self.syl_idx] - frame > .16 * FPS)
                    if (predicted - observed > (0.78 if ahead_of_stop else 1.25)
                            and self.timing.between_word_centers(frame)):
                        # A stop assigned two or more syllables ahead belonged to
                        # the abandoned estimate. It must not silence a later real closure.
                        if self.stop_anchor is not None and self.stop_anchor[0] > int(np.ceil(observed)):
                            self.stop_anchor = None
                        self.reentry_pose = self._blend_at(previous_index, previous_position - previous_index,
                                                           rate_undershoot, float(focuses[i]))[:3]
                        self.reentry_frame = frame
                        pos = observed
                    else:
                        pos = max(previous_position, predicted + float(np.clip(observed - predicted, -.36, .45)))
                    pos = min(pos, num_syl - .05)
                    idx = int(pos)
                    if idx != self.syl_idx:
                        self.syl_idx, self.frames_in_syl = idx, 1
                    self.phase = pos - idx
                self._hold_vowel(win, frame, previous_index, flux)
                self._release_onset(win, frame, labiodentals[i])
            if (self.timing is not None and self.stop_anchor == (self.syl_idx, frame)
                    and self.syl_idx not in getattr(self.timing, "anchors", {}) and self.phase > .32):
                # The closure is still audible. Start the release here, even
                # if the running tempo had already advanced into the vowel.
                self.phase = .18
                self.frames_in_syl = 1
            self.last_clause_indices[i] = self._clause_by_syllable[self.syl_idx]
            self.last_syllable_indices[i] = self.syl_idx
            self.last_syllable_phases[i] = float(self.phase)
            self.apical_schedule.sample(apical_landmarks[i], self.syl_idx, self.phase, frame + .5,
                                       pace, self.timing, apical_context[i])
            # A lateral or nasal initial closes at the front. Preserve the free passage of
            # neighbouring sibilants and of a syllable-final n. Its width follows the syllable clock.
            for k in (self.syl_idx, self.syl_idx + 1):
                if k < len(self.syllables) and self.syllables[k].get("initial") in ("l", "n"):
                    phase = self.phase - (k - self.syl_idx)
                    apical_window[i] = max(apical_window[i], np.exp(-.5*((phase-.13)/.18)**2))
                    # A weak nasal or lateral onset can outlast the predicted onset interval.
                    # Re-anchor it to the sound only while this syllable is current or imminent.
                    apical_candidate[i] |= k == self.syl_idx or self.phase >= .75
            o_tgt, o_stf, t4, bi_s, ld_s, rd_s = self._blend_at(
                self.syl_idx, self.phase, rate_undershoot, float(focuses[i]), f_support=f_support[i]
            )
            if self.reentry_pose is not None:
                remaining = max(0., 1. - (frame - self.reentry_frame + 1) / 3.)
                old_target, old_stiffness, old_tongue = self.reentry_pose
                o_tgt = o_tgt + remaining * (old_target - o_tgt)
                o_stf = o_stf + remaining * (old_stiffness - o_stf)
                t4 = t4 + remaining * (old_tongue - t4)
                if remaining == 0.:
                    self.reentry_pose = None

            # Blend slight acoustic lingual detail (15%) with phonological schedule (85%) + smooth hydrostat inertia
            t_combined = _hydrostat_constrain(0.85 * t4 + 0.15 * acoustic["tongue4"][i])
            self.prev_tongue = 0.24 * self.prev_tongue + 0.76 * t_combined

            oral_targets[i] = o_tgt * gate
            oral_stiffs[i] = o_stf * gate
            tongues[i] = self.prev_tongue * gate
            scheduled = bi_s * gate
            contact = self._stop_contact(win, self.frame_offset + i, scheduled)
            if contact_timing is not None:
                contact_timing.observe(i, self.syl_idx, self.phase, self.timing, scheduled)
            bilabials[i] = max(contact, 0.35 * float(acoustic["bilabial_stiffness"][i]))
            labiodentals[i] = max(labiodentals[i], ld_s * gate)
            roundings[i] = rd_s * gate
            gates[i] = gate

        self.f_release.apply(labiodentals, self.frame_offset, self.f_initials,
                             getattr(self.timing, "anchors", None))
        if contact_timing is not None:
            bilabials = contact_timing.refine(w, self.frame_offset, bilabials, labiodentals, roundings)
        # Independent contact predictors must not consume the first consonant, either.
        if self.frame_offset < self.initial_air_frames:
            end = self.initial_air_frames - self.frame_offset
            bilabials[:end] = labiodentals[:end] = 0.
        self.frame_offset += n
        return {
            "oral_target": oral_targets,
            "oral_stiffness": oral_stiffs,
            "tongue4": tongues,
            "apical_window": apical_window,
            "apical_candidate": apical_candidate,
            "apical_context": apical_context,
            **({"apical_landmarks": apical_landmarks} if num_syl > 1 else {}),
            "bilabial_stiffness": bilabials,
            "labiodental_stiffness": labiodentals,
            "rounding_stiffness": roundings,
            "speech_gate": gates,
            "breath": breath,
            "focus": focuses,
        }


def align_utterance(audio: np.ndarray, text: str = "") -> dict[str, np.ndarray]:
    """Convenience offline alignment over [T, 67] AudioFrames, matching streaming windowing."""
    audio = np.asarray(audio, dtype=np.float32)
    n = len(audio)
    if n == 0:
        return PhoneticCoarticulator(text).step_windows(np.empty((0, len(OFFSETS) * AUDIO_DIM), dtype=np.float32))
    indices = (np.arange(n)[:, None] + OFFSETS[None, :]).clip(0, n - 1)
    windows = audio[indices].reshape(n, -1)
    return PhoneticCoarticulator(text).step_windows(windows)
