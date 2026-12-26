[简体中文](../../README.md) · [English](../../README.en.md)

# RTX 5090 · 完整对比图集 / Full gallery

10 个场景，每个场景用 3 个种子分别跑 5 种配置，共 150 张 1024 × 1024 原始 PNG。打开任一场景文件夹，就能看到同一种子下的对比图和逐张耗时。

Each folder compares five configurations across three seeds for one prompt. All 150 images are original 1024 × 1024 PNGs. The time below each image measures the complete local HTTP request.

| 场景 / Scene | 观察重点 / What to check |
| --- | --- |
| [窗边的信 / A letter by the window](watercolor/) | 手里的信纸或信封、窗框和右上角的留白<br>The paper or envelope, window frame and space at the top right |
| [小提琴手 / Violinist](violinist/) | 眼睛、雀斑和握弓的手指<br>Eyes, freckles and the fingers holding the bow |
| [雨后夜市 / Night market after the rain](night-market/) | 两人的视线、远处的自行车和路面的倒影<br>Eye contact, distant bicycles and reflections on the wet street |
| [雪山日出 / Sunrise in the mountains](mountains/) | 山脊上的晨光和前景松针的分叉<br>Light along the ridge and fine needles in the foreground |
| [机械表 / Mechanical watch](watch/) | 表盘字标、分刻线和金属反光<br>Dial lettering, minute marks and reflections in the steel |
| [书店招牌 / Bookstore sign](bookstore/) | 蓝色招牌上的「山海书局」四个字和边框<br>The four characters 山海书局 and the border around the sign |
| [咖啡馆橱窗 / Café window](cafe/) | 玻璃上的 OPEN 7 DAYS 和多余的字样<br>The wording OPEN 7 DAYS and any stray lettering |
| [编竹篮的双手 / Basket weaving](basket-weaving/) | 手指与竹篾交叠的位置<br>Where the fingers overlap the bamboo strips |
| [红壶与柠檬 / Teapot and lemons](teapot/) | 壶左边是否正好有两颗柠檬，玻璃杯是否在右边<br>Exactly two lemons to the left of the pot, with a glass on the right |
| [弧形楼梯 / Curved staircase](staircase/) | 栏杆是否笔直，踏步边缘是否连续<br>Straight railings and continuous step edges |

## 对照方法 / Reading the results

比较编译前后的九步 BF16，可以单独看编译的影响。固定步数比较编译版 BF16 和动态 FP8，可以看量化的影响。比较同一精度的九步和六步，可以看减少采样步数会改变什么。

Compare the two nine-step BF16 outputs to isolate compilation. Hold the step count fixed and compare compiled BF16 with dynamic FP8 to study precision. Keep precision fixed and compare nine steps with six to see the effect of fewer steps.

| CSV `mode` | Precision | Steps | torch.compile |
| --- | --- | ---: | --- |
| `baseline` | BF16 | 9 | Off |
| `compiled` | BF16 | 9 | default |
| `fp8` | Dynamic FP8 | 9 | default |
| `six-bf16` | BF16 | 6 | default |
| `six` | Dynamic FP8 | 6 | default |

按 `sample_index` 和 `mode` 对照[逐张数据](measurements.csv)，可查原始提示词、种子、耗时和 SHA-256。[配对盲评](review.csv)记录三组候选与原版的 90 次 AI 评阅。每对一票，尚未经人工验收。

Match `sample_index` and `mode` in [measurements](measurements.csv) to find the prompt, seed, time and SHA-256. The [90 blind comparisons](review.csv) each have one AI vote. Human review is pending.
