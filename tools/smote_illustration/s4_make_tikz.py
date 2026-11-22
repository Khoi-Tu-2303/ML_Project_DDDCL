"""Generate the TikZ frames NN5a--NN5c (SMOTE in the authors' code) for Dynamic_DDCL_Reproduction/sections/05_analysis.tex.

Same style as the NN3 frames (nine-sample toy figures drawn by hand from the code). Numbers come from:
  s1_author_smote_trace.py   real per-bin counts of Pima (bins, selection, synthetic rows added)
  s2_parents_and_split.py    where the synthetic rows land after the authors' split
  s3_toy_example.py          the 5 + 7 sample toy bin and its two synthetic points
Output: outputs/smote_illustration/nn5_frames.tex (spliced into the slide section by hand/sed).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "smote_illustration" / "nn5_frames.tex"
FS = r"\fontsize{6}{7}\selectfont"
FS5 = r"\fontsize{5.5}{6.5}\selectfont"
FS45 = r"\fontsize{4.5}{5}\selectfont"
BLUE = "blue!60!black,fill=blue!22"
ORANGE = "orange!60!black,fill=orange!22"
SYN = "blue!60!black,dashed,thick,fill=blue!6"


def f(v):
    return f"{v:.2f}"


class Fig:
    def __init__(self):
        self.l = []

    def add(self, s):
        self.l.append(s)

    def node(self, x, y, text, size=FS, anchor="center", extra=""):
        a = "" if anchor == "center" else f"anchor={anchor},"
        self.add(rf"\node[{a}font={size}{extra}] at ({f(x)},{f(y)}) {{{text}}};")

    def box(self, x, y, text, style, w=0.58, h=0.36, size=FS):
        self.add(rf"\draw[{style},rounded corners=1pt] ({f(x)},{f(y - h / 2)}) rectangle ({f(x + w)},{f(y + h / 2)});")
        self.node(x + w / 2, y, text, size)

    def pt(self, x, y, text, kind, dx=0.0, dy=0.17, size=FS45):
        if kind == "A":
            self.add(rf"\draw[{BLUE}] ({f(x)},{f(y)}) circle (0.075);")
        elif kind == "B":
            self.add(rf"\draw[{ORANGE}] ({f(x)},{f(y)}) circle (0.075);")
        else:
            self.add(rf"\node[draw,diamond,aspect=1,inner sep=1.1pt,{SYN}] at ({f(x)},{f(y)}) {{}};")
        self.node(x + dx, y + dy, text, size)

    def line(self, p, q, style):
        self.add(rf"\draw[{style}] ({f(p[0])},{f(p[1])}) -- ({f(q[0])},{f(q[1])});")

    def tikz(self):
        return "\\begin{tikzpicture}[x=1cm,y=1cm]\n" + "\n".join(self.l) + "\n\\end{tikzpicture}"


# --------------------------------------------------------------------------------------
# NN5a: which bins get SMOTE (real Pima counts) -------------------------------------------
# --------------------------------------------------------------------------------------
pima = [  # bin, class 0, class 1  (s1_author_smote_trace.md)
    (2, 4, 17), (3, 55, 24), (4, 68, 18), (5, 26, 13), (6, 213, 126),
    (7, 25, 25), (8, 31, 7), (9, 14, 5), (10, 16, 3), (11, 48, 30)]
tot = {b: a + c for b, a, c in pima}
small = sorted(tot, key=lambda b: tot[b])[:5]                       # half of the 10 non-empty bins, fewest rows
ok = {b: (a > 3 and c > 3) for b, a, c in pima}
added = {b: abs(a - c) for b, a, c in pima if b in small and ok[b]}
assert sorted(small) == [2, 5, 8, 9, 10] and sum(added.values()) == 59, (small, added)

g = Fig()
g.node(0.0, 0.25, r"\textbf{Pima: 10 bin không rỗng (bin 1 rỗng). Mỗi ô ghi số mẫu lớp 0 / lớp 1 và tổng}", FS5 + r"", anchor="west")
x0, w, gap = 0.0, 1.10, 0.10
for k, (b, a, c) in enumerate(pima):
    x = x0 + k * (w + gap)
    if b in added:
        style, col = "green!45!black,thick,fill=green!14", "green!45!black"
    elif b in small:
        style, col = "orange!70!black,thick,fill=orange!14", "orange!70!black"
    else:
        style, col = "gray,fill=gray!10", "gray!70!black"
    g.add(rf"\draw[{style},rounded corners=1.5pt] ({f(x)},-1.30) rectangle ({f(x + w)},-0.20);")
    g.node(x + w / 2, -0.38, f"bin {b}", FS5, extra=f",text={col}")
    g.node(x + w / 2, -0.72, f"{a} / {c}", FS)
    g.node(x + w / 2, -1.08, f"tổng {tot[b]}", FS45, extra=",text=gray!60!black")
    if b in added:
        minority = 0 if a < c else 1
        g.node(x + w / 2, -1.60, rf"\textbf{{+{added[b]}}} lớp {minority}", FS5, extra=f",text={col}")
    elif b in small:
        g.node(x + w / 2, -1.60, r"chỉ 3 mẫu", FS5, extra=f",text={col}")
        g.node(x + w / 2, -1.85, r"$\Rightarrow$ bỏ qua", FS5, extra=f",text={col}")
# legend
ly = -2.35
g.add(rf"\draw[green!45!black,thick,fill=green!14,rounded corners=1pt] (0.0,{f(ly - 0.12)}) rectangle (0.32,{f(ly + 0.12)});")
g.node(0.40, ly, r"SMOTE chạy", FS5, anchor="west")
g.add(rf"\draw[orange!70!black,thick,fill=orange!14,rounded corners=1pt] (2.20,{f(ly - 0.12)}) rectangle (2.52,{f(ly + 0.12)});")
g.node(2.60, ly, r"nửa nhỏ nhất nhưng có lớp $\leq 3$ mẫu: bỏ qua", FS5, anchor="west")
g.add(rf"\draw[gray,fill=gray!10,rounded corners=1pt] (7.70,{f(ly - 0.12)}) rectangle (8.02,{f(ly + 0.12)});")
g.node(8.10, ly, r"không thuộc nửa nhỏ nhất", FS5, anchor="west")
fig_a = g.tikz()

# --------------------------------------------------------------------------------------
# NN5b: how one synthetic point is made (toy bin 5 + 7, s3_toy_example.py) ----------------
# --------------------------------------------------------------------------------------
A = {"a1": (0.6, 0.8), "a2": (1.5, 1.5), "a3": (2.3, 0.7), "a4": (1.0, 2.4), "a5": (2.0, 2.2)}
B = {"b1": (2.9, 1.5), "b2": (3.5, 2.4), "b3": (3.0, 3.2), "b4": (2.0, 3.3), "b5": (3.6, 0.9), "b6": (1.2, 3.4), "b7": (2.6, 2.7)}
S = {"s1": ("a2", "a4", 0.292), "s2": ("a1", "a3", 0.709)}
SC = {k: tuple(round(A[a][i] + u * (A[b][i] - A[a][i]), 3) for i in (0, 1)) for k, (a, b, u) in S.items()}
assert SC["s1"] == (1.354, 1.763) and SC["s2"] == (1.805, 0.729), SC            # as printed by s3_toy_example.py
KNN_A2 = ["a5", "a4", "a3"]
SX, SY = 0.80, 0.60                                                   # toy coordinates -> cm (panels are schematic)
PX = [0.0, 4.15, 8.30]
YT = -0.30
PH = 2.50                                                             # panel height


def P(panel, xy):
    return PX[panel] + 0.35 + SX * xy[0], YT - PH + 0.60 + 0.52 * (xy[1] - 0.4)


# label offsets that avoid collisions in panels 2 and 3 (a2 sits right next to s1)
OFF = {"a2": (0.20, -0.12), "s1": (-0.22, 0.05), "s2": (0.0, -0.17)}

g = Fig()
heads = [r"\textbf{(1) Trước: A có 5, B có 7 mẫu}", r"\textbf{(2) Nội suy giữa hai mẫu lớp A}", r"\textbf{(3) Sau: A có 7, B có 7 mẫu}"]
for i, h in enumerate(heads):
    g.node(PX[i], 0.12, h, FS5, anchor="west")
for i in range(3):                                                    # panel frames
    g.add(rf"\draw[gray!50,rounded corners=1pt] ({f(PX[i])},{f(YT - PH)}) rectangle ({f(PX[i] + 3.85)},{f(YT)});")


def draw_points(panel, with_synth, with_off):
    for n, xy in B.items():
        g.pt(*P(panel, xy), n, "B")
    for n, xy in A.items():
        dx, dy = OFF[n] if (with_off and n in OFF) else (0.0, 0.17)
        g.pt(*P(panel, xy), n, "A", dx=dx, dy=dy)
    if with_synth:
        for s in S:
            dx, dy = OFF[s]
            g.pt(*P(panel, SC[s]), s, "S", dx=dx, dy=dy)


# panel 1: a2 and its 3 nearest neighbours
for n in KNN_A2:
    g.line(P(0, A["a2"]), P(0, A[n]), "gray,dotted,thick")
draw_points(0, False, False)
g.node(PX[0] + 0.1, YT - PH + 0.13, r"chấm: 3 láng giềng gần nhất của a2", FS45, anchor="west", extra=",text=gray!60!black")
# panel 2: interpolation
for s, (a, b, u) in S.items():
    g.line(P(1, A[a]), P(1, A[b]), "blue!60!black,dashed")
draw_points(1, True, True)
g.node(PX[1] + 0.15, YT - PH + 0.34, r"$s_1=a_2+0{,}29\,(a_4-a_2)$", FS5, anchor="west")
g.node(PX[1] + 0.15, YT - PH + 0.14, r"$s_2=a_1+0{,}71\,(a_3-a_1)$", FS5, anchor="west")
# panel 3: result
draw_points(2, True, True)
# order strip
sy = YT - PH - 0.35
g.node(0.0, sy, r"\textbf{Thứ tự bin:}", FS5, anchor="west")
x = 1.75
for n in list(A):
    g.box(x, sy, n, BLUE, w=0.46, h=0.30)
    x += 0.50
for n in list(B):
    g.box(x, sy, n, ORANGE, w=0.46, h=0.30)
    x += 0.50
g.add(rf"\draw[gray,dashed] ({f(x + 0.01)},{f(sy - 0.25)})--({f(x + 0.01)},{f(sy + 0.25)});")
x += 0.10
for s in S:
    g.box(x, sy, s, SYN, w=0.46, h=0.30)
    x += 0.50
g.node(x + 0.05, sy, r"tổng hợp: nối cuối bin", FS5, anchor="west", extra=",text=blue!60!black")
fig_b = g.tikz()

# --------------------------------------------------------------------------------------
# NN5c: SMOTE before the split (same 14 rows, two possible draws) ------------------------
# --------------------------------------------------------------------------------------
rows14 = list(A) + list(B) + list(S)
BW, BH = 0.45, 0.30


def kind_style(n):
    return SYN if n.startswith("s") else (BLUE if n.startswith("a") else ORANGE)


def case(g, x0, title, train, test, val, arrows, test_idx):
    """Three lanes (train / test / val). `train` order is only for display; arrows = (parent, synthetic, parent_is_in_test)."""
    assert len(train) == 10 and len(val) == 3 and len(test) == 1 and set(train + test + val) == set(rows14)
    g.node(x0, 0.20, title, FS5, anchor="west")
    pos, step = {}, BW + 0.04
    lanes = [("train", train, -0.55, "Train (10)"), ("test", test, -1.25, "Test (1)"), ("val", val, -1.95, "Val (3)")]
    for lane, names, y, lab in lanes:
        g.node(x0, y, lab, FS45, anchor="west")
        for i, n in enumerate(names):
            xx = x0 + 1.20 + (test_idx if lane == "test" else i) * step
            g.box(xx, y, n, kind_style(n) + (",draw=red!70!black,line width=0.9pt" if lane == "test" else ""), w=BW, h=BH)
            pos[n] = (xx, y)
    for src, dst, bad in arrows:
        (sx, sy_), (dx, dy_) = pos[src], pos[dst]
        st = f"->,{'red!70!black,thick' if bad else 'gray'},dashed"
        if sy_ == dy_:                                           # same lane, adjacent boxes: side to side
            a, b = (sx + BW, dx) if sx < dx else (sx, dx + BW)
            g.add(rf"\draw[{st}] ({f(a)},{f(sy_)}) -- ({f(b)},{f(dy_)});")
        else:
            down = sy_ > dy_
            g.add(rf"\draw[{st}] ({f(sx + BW / 2)},{f(sy_ - 0.15 if down else sy_ + 0.15)}) -- ({f(dx + BW / 2)},{f(dy_ + 0.15 if down else dy_ - 0.15)});")


g = Fig()
case(g, 0.0, r"\textbf{Lần chia 1: mẫu test là mẫu tổng hợp}",
     ["a1", "a2", "a4", "a3", "b1", "b2", "b4", "b5", "b6", "s2"], ["s1"], ["a5", "b3", "b7"],
     [("a2", "s1", False), ("a4", "s1", False)], test_idx=2)
case(g, 6.50, r"\textbf{Lần chia 2: mẫu test là a3}",
     ["a1", "s2", "a2", "a4", "b1", "b2", "b4", "b5", "b6", "s1"], ["a3"], ["a5", "b3", "b7"],
     [("a3", "s2", True), ("a1", "s2", False)], test_idx=1)
g.node(0.0, -2.42, r"mũi tên đứt: mẫu tổng hợp được nội suy từ hai mẫu thật", FS45, anchor="west", extra=",text=gray!60!black")
g.node(6.50, -2.42, r"đỏ: s$_2$ nằm trong train nhưng nội suy từ a$_3$ của tập test", FS45, anchor="west", extra=",text=red!70!black")
fig_c = g.tikz()

# --------------------------------------------------------------------------------------
frames = rf"""% =========================================================================
% NN5a--NN5c: SMOTE trong code tac gia (dataset.py:216-280). Hinh sinh boi
% ML_Project_DDDCL/tools/smote_illustration/s4_make_tikz.py; so lieu thuc: outputs/smote_illustration/s1..s3.
% =========================================================================
\begin{{frame}}{{NN5a: SMOTE trong code tác giả: bin nào được sinh mẫu}}
\scriptsize
\begin{{itemize}}
  \item \textbf{{Paper}}~\rn{{static}}: ``nếu $|q|<3$ thì $q\leftarrow$ SMOTE$(q)$'', không nói sinh bao nhiêu mẫu.
  \item \textbf{{Code tác giả}}~\rn{{code}}, trên \emph{{bin đã gộp các lớp}} (NN3c). Ba bước, ba chỗ trong code:
\end{{itemize}}
\vspace{{-3pt}}
{{\fontsize{{6.5}}{{7.8}}\selectfont
\hangindent=2.2em\hangafter=1\hspace{{1.2em}}\texttt{{distribution.py:36}}: \texttt{{oversample\_quantile=True}} cho 4 chiến lược có curriculum, truyền vào \texttt{{prepare\_curriculum}} (\texttt{{dataset.py:298}}).\par
\hangindent=2.2em\hangafter=1\hspace{{1.2em}}\texttt{{Dataset.assign\_quantiles}} (\texttt{{dataset.py:217--219}}): \texttt{{smallest\_quantiles}} = một nửa số bin \textbf{{ít mẫu nhất}}.\par
\hangindent=2.2em\hangafter=1\hspace{{1.2em}}\texttt{{Dataset.divide\_by\_quantile}} (\texttt{{dataset.py:273--281}}): \texttt{{sufficient\_samples}} = \textbf{{mọi lớp $>3$ mẫu}}; rồi \texttt{{SMOTE(sampling\_strategy='minority', k\_neighbors=3).fit\_resample}}, không \texttt{{random\_state}}.\par}}

\vspace{{1pt}}
\begin{{center}}
{fig_a}
\end{{center}}

\vspace{{-2pt}}
{{\fontsize{{6.5}}{{7.8}}\selectfont\hspace{{1.2em}}Pima thêm $13+13+24+9=59$ mẫu vào 768 mẫu thật; Cancer $+15$, Haberman $+1$, Liver $+1$, New-Thyroid $0$. Code nhóm: \texttt{{within\_bin\_minority\_v1}} (\texttt{{resample.py}}), tắt ở kết quả chính thức.\par}}

\vfill
\refs{{\rf{{code}}}}

\note{{Hình dùng số liệu thật của Pima, chạy nguyên văn hàm của tác giả. Bài Static viết SMOTE được áp khi một quantile có dưới ba mẫu, và không nói sinh bao nhiêu. Code làm khác: sau khi gộp các lớp thành bin, nó bỏ bin có tổng không quá ba mẫu, lấy một nửa số bin còn lại có tổng mẫu nhỏ nhất, rồi chỉ giữ bin mà mọi lớp đều có hơn ba mẫu. Pima có mười bin không rỗng, nên năm bin nhỏ nhất là bin 10, 9, 2, 8, 5, theo thứ tự tổng 19, 19, 21, 38, 39. Bin 10 có lớp 1 chỉ ba mẫu nên bị bỏ qua; bốn bin còn lại chạy SMOTE. Trong mỗi bin, tham số minority chỉ nâng lớp ít nhất lên bằng lớp đông nhất: bin 2 có 4 và 17 mẫu nên thêm 13 mẫu lớp 0, bin 5 thêm 13, bin 8 thêm 24, bin 9 thêm 9, tổng 59 mẫu, tức 7,1\% pool. Haberman và Liver chỉ thêm một mẫu mỗi tập vì các bin đủ điều kiện gần như đã cân bằng; Cancer thêm 15; New-Thyroid không bin nào đủ điều kiện nên không có SMOTE. Code nhóm cài một phiên bản khác: xét mọi bin, mặc định nâng mọi lớp không phải lớp đông nhất, có random\_state theo seed, và chạy trên train sau khi chia; phiên bản này tắt trong mọi kết quả chính thức.}}
\end{{frame}}

% -------------------------------------------------------------------------
\begin{{frame}}{{NN5b: SMOTE sinh một mẫu như thế nào}}
\scriptsize
\begin{{itemize}}
  \item Mỗi mẫu tổng hợp: chọn mẫu gốc $a$ của lớp thiểu số, chọn ngẫu nhiên một trong $k=3$ láng giềng cùng lớp $b$, $s=a+u\,(b-a)$ với $u\sim U(0,1)$; nội suy do \texttt{{imblearn.SMOTE.fit\_resample}} làm (\texttt{{dataset.py:279}}).
\end{{itemize}}
\vspace{{-3pt}}
{{\fontsize{{6.5}}{{7.8}}\selectfont
\hangindent=2.2em\hangafter=1\hspace{{1.2em}}\texttt{{Dataset.divide\_by\_quantile}} (\texttt{{dataset.py:281}}): \texttt{{pd.concat([data\_resampled, label\_resampled])}}, mẫu tổng hợp \textbf{{nối vào cuối bin}}; sau đó \texttt{{sort\_index()}} (Point, dòng 287) hoặc sắp theo số mẫu (Density, dòng 290).\par
\hangindent=2.2em\hangafter=1\hspace{{1.2em}}\texttt{{calculate\_centroids}} (dòng 83) tạo \texttt{{dist\_centroid}}, \texttt{{data\_points\_to\_quantiles}} (dòng 246) tạo \texttt{{rank}}: SMOTE nhận cả hai làm đặc trưng, chỉ bỏ ở dòng 294. Cột nguyên bị cắt về nguyên vì \texttt{{imblearn}} ép về kiểu cột.\par}}

\vspace{{1pt}}
\begin{{center}}
{fig_b}
\end{{center}}

\vfill
\refs{{\rf{{code}}\\\rf{{smote}}}}

\note{{Hình dùng một bin giả định, tính bằng chính hàm SMOTE với cùng tham số như code tác giả, rồi chép toạ độ vào hình. Bin này có năm mẫu lớp A màu xanh và bảy mẫu lớp B màu cam; hai chiều là hai đặc trưng. Panel một: lớp A là lớp ít mẫu nhất; nét chấm là ba láng giềng gần nhất của a2 trong lớp A, gồm a5, a4, a3. Panel hai: SMOTE lặp hai lần để nâng lớp A từ năm lên bảy. Lần thứ nhất lấy a2 và láng giềng a4 với u bằng 0,29, cho s1; lần thứ hai lấy a1 và a3 với u bằng 0,71, cho s2. Cả hai nằm đúng trên đoạn nối, hình thoi nét đứt là mẫu tổng hợp. Panel ba: sau SMOTE lớp A có bảy mẫu, bằng lớp B. Hàng dưới là thứ tự các dòng trong bin: các dòng thật theo thứ tự lớp, mẫu tổng hợp nối ở cuối. Hai chi tiết cài đặt nằm ngoài hình: cột kiểu nguyên bị cắt về số nguyên vì imblearn ép giá trị về kiểu của cột, và SMOTE nhìn thấy cả hai cột phụ dist\_centroid và rank, được bỏ sau đó. Nguồn: kho GitHub của tác giả, tài liệu tham khảo số 14, và bài SMOTE gốc, số 17.}}
\end{{frame}}

% -------------------------------------------------------------------------
\begin{{frame}}{{NN5c: SMOTE chạy trước khi chia train, val, test}}
\scriptsize
\begin{{itemize}}
  \item \texttt{{prepare\_curriculum}} trả về bảng đã có mẫu tổng hợp; \texttt{{experiments\_neural\_network}} chia bảng đó \emph{{sau}}: \texttt{{validation\_df = train\_dataset.sample(frac=0.2)}}, rồi (một mô hình) \texttt{{test\_data = training\_df.sample(frac=0.1)}} (\texttt{{curriculum\_lib.py:238--247}}). Mẫu tổng hợp mang thông tin của hai mẫu gốc, dù rơi vào phần nào.
\end{{itemize}}

\vspace{{1pt}}
\begin{{center}}
{fig_c}
\end{{center}}

\vspace{{-2pt}}
\begin{{center}}
\fontsize{{6.5}}{{7.5}}\selectfont
\renewcommand{{\arraystretch}}{{1.05}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
  \toprule
  Tập (30 lần) & Tổng hợp & Test là tổng hợp & Trong đó cả 2 gốc ở train & Tổng hợp ở train có gốc ở test \\
  \midrule
  Pima & 59 & 7.3\% & 51\% & 15\% \\
  Cancer & 15 & 2.9\% & 64\% & 14\% \\
  \bottomrule
\end{{tabular}}
\end{{center}}
\vspace{{-3pt}}
{{\fontsize{{5.5}}{{6.5}}\selectfont Haberman và Liver chỉ có 1 mẫu tổng hợp nên không đo được. Chế độ ensemble đọc test từ file riêng: ở đó mẫu tổng hợp chỉ vào train và validation.\par}}

\vfill
\refs{{\rf{{code}}}}

\note{{Hình dùng lại mười bốn dòng của bin giả định: năm mẫu A, bảy mẫu B và hai mẫu tổng hợp s1, s2. Code tác giả chạy SMOTE trước, rồi chia bảng kết quả bằng lấy mẫu ngẫu nhiên: hai mươi phần trăm làm validation, mười phần trăm phần còn lại làm test. Với mười bốn dòng, đó là ba dòng validation và một dòng test. Lần chia một: mẫu test rơi đúng vào s1, được nội suy từ a2 và a4 đều nằm trong train, nên mẫu test là một điểm trên đoạn nối hai mẫu train. Lần chia hai: mẫu test là a3 thật, nhưng s2 trong train được nội suy từ a1 và a3, nên thông tin của mẫu test đã nằm trong train. Bảng cho số đo thật, chạy ba mươi lần code tác giả: ở Pima, 7,3\% dòng test là mẫu tổng hợp, và một nửa số đó có cả hai mẫu gốc nằm trong train; 15\% mẫu tổng hợp trong train có ít nhất một mẫu gốc nằm trong test. Cancer tương tự. Ở Haberman và Liver chỉ có một mẫu tổng hợp nên không đo được. Chế độ ensemble của Table 3 đọc test từ file riêng, nên mẫu tổng hợp không vào test ở đó. Phần ảnh hưởng lên accuracy ở slide kế tiếp.}}
\end{{frame}}

"""
OUT.write_text(frames, encoding="utf-8")
print("wrote", OUT, len(frames))
