import io, sys

ok = True


def patch(path, pairs):
    global ok
    s = io.open(path, encoding='utf-8').read()
    for a, b, tag in pairs:
        if a in s:
            s = s.replace(a, b, 1)
            print("ok", path.split('/')[-1], tag)
        else:
            ok = False
            print("MISS", path.split('/')[-1], tag)
    io.open(path, 'w', encoding='utf-8').write(s)


report = '/home/ithea/projects/rl/grpo/report.md'
patch(report, [
    # F1: four bare §8 pointers
    (r"""（其中"正支的次优顶点排除"**第三轮已撤回**，见 §8）""",
     r"""（其中"正支的次优顶点排除"**第三轮已撤回**）""", "F1-a"),
    (r"""（(H) $\Rightarrow$ 无内部平衡点），见 §8。""",
     r"""（(H) $\Rightarrow$ 无内部平衡点，定理 17.8-D/D1）。""", "F1-b"),
    (r"""不需要 (H4)；见 §8）；""", r"""不需要 (H4)）；""", "F1-c"),
    (r"""**原 O-5（13.26-full 的 (i)）已于第二十六轮关闭**（§8，定理 13.33 $+$ 推论 13.35）。""",
     r"""**原 O-5（13.26-full 的 (i)）已关闭**（定理 13.33 $+$ 推论 13.35）。""", "F1-d"),
])

readme = '/home/ithea/projects/rl/grpo/README.md'
patch(readme, [
    (r"见 `report.md` §8.3）。", r"见 `report.md` 的定理 13.5 与注 17.8-A0）。", "README-a"),
    (r"§8 两轮修订记录（含「发现原命题为假」清单）。", r"§8 数值常数、DAG 与脚本。", "README-b"),
])

sys.exit(0 if ok else 1)
