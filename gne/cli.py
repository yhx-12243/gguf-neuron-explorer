"""gne CLI。设计文档 §7。gne.api 的薄封装。

通用选项（--model、--root、--n-gpu-layers、--n-ctx、--n-seq-max、--seed、-v、--json）
可以放在 `gne --model X steer ...` 和 `gne steer --model X ...` 任一位置。
使用 --json 时，stdout 只输出 JSON（§6.13 (a)）；供人阅读的显示走 stderr。
"""

from __future__ import annotations

import functools
import inspect
import json
import re
import sys
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from .schemas import SCHEMA_VERSION
from .steer import GneError

app = typer.Typer(add_completion=False, no_args_is_help=True, help="检查并操控 GGUF 的 MLP 神经元")
stats_app = typer.Typer(no_args_is_help=True, help="统计（残差范数 ρ_L、神经元激活值）")
app.add_typer(stats_app, name="stats")
lens_app = typer.Typer(no_args_is_help=True, help="初筛（logit lens、steer lens）")
app.add_typer(lens_app, name="lens")
heads_app = typer.Typer(no_args_is_help=True, help="注意力头（对照分析、关注目标、档案，CHANGE-04）")
app.add_typer(heads_app, name="heads")
experts_app = typer.Typer(no_args_is_help=True, help="MoE 专家（对照分析、档案，CHANGE-05）")
app.add_typer(experts_app, name="experts")
# gne direction(方向を作る)は、サブコマンドが無ければ従来どおり動くグループ。gne direction score は速い指標(CHANGE-06 B)
direction_app = typer.Typer(no_args_is_help=False, invoke_without_command=True)
app.add_typer(direction_app, name="direction")
nw_app = typer.Typer(no_args_is_help=True, help="FiSH（Formula-instantiated Scene-gated Hidden units）：计算生成的神经元（mode: nw。无需训练，用计算出的权重覆盖神经元，docs/fish.md）")
app.add_typer(nw_app, name="nw")
from .modal_cli import modal_app  # noqa: E402
app.add_typer(modal_app, name="modal")
headproj_app = typer.Typer(no_args_is_help=True, help="导出注意力头的方向分量投影（mode: proj，CHANGE-06 E）")
app.add_typer(headproj_app, name="headproj")
inkling_app = typer.Typer(no_args_is_help=True, help="Inkling 2（inkling2_loop）专用：只读取内部的工具（docs/inkling2.md）")
app.add_typer(inkling_app, name="inkling")


@dataclass
class Common:
    model: Optional[Path] = None
    root: Optional[Path] = None
    n_gpu_layers: int = -1
    n_ctx: int = 4096
    n_seq_max: int = 8
    seed: int = 0
    verbose: bool = False
    json: bool = False
    mmproj: Optional[Path] = None
    no_proj_correction: bool = False      # v0.9.0: 出力のあとに正規化がある層の射影・ablate を補正しない(v0.8.x と同じ計算)

    def merged(self, over: dict) -> Common:
        kw = {k: v for k, v in over.items() if v is not None and k not in ("verbose", "json", "no_proj_correction")}
        return replace(self, **kw, verbose=self.verbose or bool(over.get("verbose")),
                       json=self.json or bool(over.get("json")),
                       no_proj_correction=self.no_proj_correction or bool(over.get("no_proj_correction")))

    def session(self, model: Optional[Path] = None):
        from .api import Session
        path = model or self.model
        if path is None:
            raise GneError("BAD_ARGS", "请指定 GGUF", "--model 或环境变量 GNE_MODEL")
        s = Session(path, root=self.root, n_gpu_layers=self.n_gpu_layers, n_ctx=self.n_ctx,
                    n_seq_max=self.n_seq_max, seed=self.seed, verbose=self.verbose, progress=self.progress,
                    mmproj=self.mmproj)
        s.proj_correction = not self.no_proj_correction
        if s.weights.inkling is not None:            # Inkling 2: 使えるコマンドだけ通す(ほかは読み込む前に止める。inkling.py)
            from .inkling import check_command
            try:
                check_command(s.weights.inkling, getattr(self, "command", None))
            except GneError:
                s.close()
                raise
        return s

    def progress(self, done: int, total: int, stage: str) -> None:
        now = time.monotonic()
        if done != total and now - getattr(self, "_last_progress", 0.0) < 0.5:   # 0.5 秒ごとに間引く
            return
        self._last_progress = now
        if self.json:
            _emit({"progress": {"stage": stage, "done": done, "total": total}})
        else:
            print(f"\r{stage}: {done}/{total}", end="\n" if done == total else "", file=sys.stderr, flush=True)

    def human(self, text: str) -> None:
        print(text, file=sys.stderr if self.json else sys.stdout, flush=True)


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, default=_json_default) + "\n")
    sys.stdout.flush()


def _json_default(x):
    import numpy as np
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return str(x)


def _common_params() -> list[inspect.Parameter]:
    """附加到各命令的通用选项。默认以 None 接收，再叠加到分组侧（gne --model X ...）的值上。"""
    K = inspect.Parameter.KEYWORD_ONLY
    return [
        inspect.Parameter("model", K, annotation=Optional[Path],
                          default=typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF 文件")),
        inspect.Parameter("root", K, annotation=Optional[Path],
                          default=typer.Option(None, "--root", envvar="GNE_ROOT", help="保存位置（默认 ~/.gne）")),
        inspect.Parameter("n_gpu_layers", K, annotation=Optional[int],
                          default=typer.Option(None, "--n-gpu-layers", help="加载到 GPU 的层数（-1 = 全部）")),
        inspect.Parameter("n_ctx", K, annotation=Optional[int],
                          default=typer.Option(None, "--n-ctx", help="上下文长度（序列间共享）")),
        inspect.Parameter("n_seq_max", K, annotation=Optional[int],
                          default=typer.Option(None, "--n-seq-max", help="单批最大序列数")),
        inspect.Parameter("seed", K, annotation=Optional[int], default=typer.Option(None, "--seed")),
        inspect.Parameter("mmproj", K, annotation=Optional[Path],
                          default=typer.Option(None, "--mmproj", envvar="GNE_MMPROJ",
                                               help="用于音频输入的 mmproj（默认使用模型同目录下的 mmproj*.gguf）")),
        inspect.Parameter("verbose", K, annotation=bool,
                          default=typer.Option(False, "--verbose", "-v", help="输出 llama.cpp 日志")),
        inspect.Parameter("json", K, annotation=bool,
                          default=typer.Option(False, "--json", help="stdout 只输出 JSON")),
        inspect.Parameter("no_proj_correction", K, annotation=bool,
                          default=typer.Option(False, "--no-proj-correction",
                                               help="对输出之后有归一化的模型，不校正投影（proj）和 ablate"
                                                    "（与 v0.8.x 相同的计算。需要在与以前相同的作用方式下应用无记录的旧配方时）")),
    ]


_COMMON_NAMES = [p.name for p in _common_params()]


def gne_command(typer_app: typer.Typer, name: str, schema_name: str | None = None):
    """将主体函数 f(c: Common, holder: dict, ...) -> (payload, human_text, exit_code) 注册为命令。
    在 holder["session"] 中放入 Session 后，可用于信封的 model_id 和收尾处理。"""

    def deco(f: Callable):
        sig = inspect.signature(f, eval_str=True)
        own = list(sig.parameters.values())[2:]                       # c と holder を除く
        ctx_param = inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=typer.Context)

        @functools.wraps(f)
        def wrapper(ctx: typer.Context, **kwargs):
            over = {k: kwargs.pop(k) for k in _COMMON_NAMES}
            c = (ctx.obj or Common()).merged(over)
            _run(c, schema_name or name, f, kwargs)

        wrapper.__signature__ = sig.replace(parameters=[ctx_param, *own, *_common_params()])
        wrapper.__annotations__ = {}
        typer_app.command(name)(wrapper)
        return f

    return deco


def gne_callback(typer_app: typer.Typer, name: str):
    """gne_command と同じ形の本体を、サブコマンドを持つグループの callback として登録する(サブコマンドが無いときだけ動く)。"""

    def deco(f: Callable):
        sig = inspect.signature(f, eval_str=True)
        own = list(sig.parameters.values())[2:]
        ctx_param = inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=typer.Context)

        @functools.wraps(f)
        def wrapper(ctx: typer.Context, **kwargs):
            if ctx.invoked_subcommand is not None:
                return
            over = {k: kwargs.pop(k) for k in _COMMON_NAMES}
            c = (ctx.obj or Common()).merged(over)
            _run(c, name, f, kwargs)

        wrapper.__signature__ = sig.replace(parameters=[ctx_param, *own, *_common_params()])
        wrapper.__annotations__ = {}
        typer_app.callback(invoke_without_command=True)(wrapper)
        return f

    return deco


def _envelope(command: str, c: Common, session=None) -> dict:
    if session is not None:
        return session.envelope(command)
    from .engine import Engine
    return {"schema_version": SCHEMA_VERSION, "command": command, "model_id": None,
            "llama_cpp_version": Engine.llama_cpp_version(), "seed": c.seed,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "warnings": []}


def _run(c: Common, command: str, f: Callable, kwargs: dict) -> None:
    holder: dict = {}
    code = 0
    c.command = command                              # c.session() が、Inkling 2 で使えるコマンドかを確かめる
    try:
        payload, human, code = f(c, holder, **kwargs)
        s = holder.get("session")
        if c.json:
            _emit({**_envelope(command, c, s), **payload})
        else:
            if human:
                c.human(human)
            for w in (s.warnings if s else []):
                print(f"警告：{w}", file=sys.stderr)
    except GneError as e:
        _fail(c, command, holder.get("session"), e.code, e.message, e.hint)
        code = 1
    except Exception as e:  # noqa: BLE001
        if c.verbose:
            import traceback
            traceback.print_exc()
        _fail(c, command, holder.get("session"), "INTERNAL", f"{type(e).__name__}: {e}", None)
        code = 1
    finally:
        s = holder.get("session")
        if s is not None:
            s.close()
    if code:
        raise typer.Exit(code)


def _fail(c: Common, command: str, session, code: str, message: str, hint: str | None) -> None:
    if c.json:
        _emit({**_envelope(command, c, session), "error": {"code": code, "message": message, "hint": hint}})
    else:
        print(f"错误[{code}]：{message}" + (f"\n提示：{hint}" if hint else ""), file=sys.stderr)


@app.callback()
def main(ctx: typer.Context,
         model: Optional[Path] = typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF 文件"),
         root: Optional[Path] = typer.Option(None, "--root", envvar="GNE_ROOT", help="保存位置（默认 ~/.gne）"),
         n_gpu_layers: int = typer.Option(-1, "--n-gpu-layers", help="加载到 GPU 的层数（-1 = 全部）"),
         n_ctx: int = typer.Option(4096, "--n-ctx", help="上下文长度（序列间共享）"),
         n_seq_max: int = typer.Option(8, "--n-seq-max", help="单批最大序列数"),
         seed: int = typer.Option(0, "--seed"),
         verbose: bool = typer.Option(False, "--verbose", "-v", help="输出 llama.cpp 日志"),
         json_: bool = typer.Option(False, "--json", help="stdout 只输出 JSON"),
         mmproj: Optional[Path] = typer.Option(None, "--mmproj", envvar="GNE_MMPROJ",
                                               help="用于音频输入的 mmproj（默认使用模型同目录下的 mmproj*.gguf）"),
         no_proj_correction: bool = typer.Option(False, "--no-proj-correction",
                                                 help="对输出之后有归一化的模型，不校正投影（proj）和 ablate（与 v0.8.x 相同的计算）")):
    ctx.obj = Common(model, root, n_gpu_layers, n_ctx, n_seq_max, seed, verbose, json_, mmproj, no_proj_correction)


# --- 表示の補助 ------------------------------------------------------------------------------------------

def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _table(rows: list[tuple[str, str]]) -> str:
    w = max(_width(k) for k, _ in rows)
    return "\n".join(f"{k}{' ' * (w - _width(k))}  {v}" for k, v in rows)


def parse_layers(spec: Optional[str]) -> Optional[list[int]]:
    """"all" / "10-16" / "1,5,9-12" → 层列表（all 为 None）。数字之间可以用空格代替逗号("11 18 23")。
    所有以字符串接收层指定之处（--layers、--stack-layers，以及作业、MCP、UI 的 layers / stack_layers）都通过此函数解析。"""
    if spec is None or spec.strip() == "all":
        return None
    out: list[int] = []
    parts = [x for x in re.sub(r"(?<=\d)\s+(?=\d)", ",", spec.strip()).split(",") if x.strip()]
    if not parts:
        raise GneError("BAD_ARGS", f"无法解析层指定 {spec!r}", "all / 10-16 / 1,5,9-12")
    for part in parts:
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not m or (m.group(2) is not None and int(m.group(2)) < int(m.group(1))):
            raise GneError("BAD_ARGS", f"无法解析层指定 {spec!r}", "all / 10-16 / 1,5,9-12")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out.extend(range(a, b + 1))
    return sorted(set(out))


def _keyed_who(kind: str, expert=None) -> str:
    """keyed の書き込み先の短い書き方(ユニットの記法と同じ: ffn / attn / S / Ee)。"""
    return {"ffn": "ffn", "attn": "attn", "shared": "S"}.get(kind, f"E{expert}")


def _units_text(units: list[dict]) -> str:
    rows = []
    for u in units:
        if u.get("mode") == "keyed":                         # CHANGE-07: α は raw(d = r_L)
            a = u.get("alpha", u.get("k"))
            size = ""
            if u.get("norm"):
                size = f"、在键产生反应的位置 |α|‖r_L‖={u['norm']:.2f}" + (
                    f"(残差范数 ρ_L 的 {u['rel_push']:.2f} 倍)" if u.get("rel_push") is not None else "")
            rows.append(f"  L{u['layer']} {_keyed_who(u['kind'], u.get('expert'))} keyed α={a:+g} @{u.get('direction')} #{u.get('key')}(仅在键 κ 产生反应的状态写入方向，以 LoRA 应用{size})")
            continue
        who = {"neuron": f"N{u['neuron']}", "random": f"random{u['seed']}", "head": f"H{u.get('head')}"}.get(
            u["kind"], f"dir:{u.get('direction')}")
        if u.get("mode") == "proj":                          # CHANGE-06(ニューロンは ffn_down の列)
            rows.append(f"  L{u['layer']} {who} s{u['k']:g} @{u.get('direction')}"
                        f"（从写入方向分量中减去 {u['k']:g} 倍，以 LoRA 应用）")
            continue
        if u.get("mode") == "query":
            rows.append(f"  L{u['layer']} {who} query {u.get('direction')} ×{u['k']:g}")
            continue
        if u.get("mode") == "route":
            rows.append(f"  L{u['layer']} E{u.get('expert')} route {u['dose']:+g}")
            continue
        if u.get("mode") == "gain":
            rows.append(f"  L{u['layer']} {who} ×{u['k']:g}（gain：输出放大 {u['k']:g} 倍，以 LoRA 应用）")
            continue
        rp = f"rel_push {u['rel_push']:.2f}、ρ={u['rho']:.2f}" if u.get("rel_push") is not None else "ρ 未知"
        add = f"、相当于激活值 {u['add']:+.3g}" if u.get("add") is not None else ""
        if u.get("diff_rel") is not None:
            add += f"、平均差的 {u['norm'] / (u['diff_rel'] * u['rho']):.2f} 倍"
        rows.append(f"  L{u['layer']} {who} dose {u['dose']:+g}: ‖v‖={u['norm']:.2f}({rp}{add})")
    return "\n".join(rows)


# --- info / probe / verify / bench ---------------------------------------------------------------------

def _span(a: int, b: int) -> str:
    return f"{a}" if a == b else f"{a}〜{b}"


def _inkling_rows(ink: dict) -> list[tuple[str, str]]:
    """gne info の Inkling 2 の行(層の並び・段の表・attention・専門家・gne の対応)。"""
    rows = []
    if ink["n_passes"] > 1:
        a, b = ink["core_start"], ink["core_end"] - 1
        rows.append(("重复", f"第 {a}～{b} 层连续执行 {ink['n_passes']} 次（执行顺序的段 {ink['n_steps']}。从第 2 次起从第 {a - 1} 层的"
                     f"输出重新开始，上一轮的流通过秩 {ink['gate_rank']} 的门控混合"
                     + ("）" if not ink.get("varying") else "。这是用不同次数训练的模型）")))
    starts = "、".join(str(L) for L in range(0, ink["n_stored"], ink["block"]))
    rows.append(("残差流", f"第 {starts} 层开始新的流（各子层将此前所有流与当前流经 RMS 归一化，"
                 "并用学习到的查询加权后相加再读取。深度方向注意力）"))
    nh, nkv = ink.get("n_head"), ink.get("n_head_kv")
    nh = nh[0] if isinstance(nh, list) and len(set(nh)) == 1 else nh
    nkv = nkv[0] if isinstance(nkv, list) and len(set(nkv)) == 1 else nkv
    full = ink["full_layers"]
    rows.append(("attention", f"头 {nh}（KV {nkv}）、宽度 {ink.get('head_dim')}、无 RoPE（相对位置偏置）。滑动窗口（sliding window、"
                 f"{ink['window']} token）{len(ink['swa']) - len(full)} 层，全局层 {', '.join(map(str, full))}"))
    ex = ink.get("experts") or {}
    types = "、".join(f"{k}：" + "、".join(f"{q} {len(Ls)} 层" for q, Ls in v.items()) for k, v in (ex.get("types") or {}).items())
    sc = ex.get("scaled_layers") or {}
    scaled = sorted({L for Ls in sc.values() for L in Ls})
    rows.append(("专家", f"每个 token 使用 {ink.get('expert_used')} 个，宽度 {ink.get('expert_width')}（门控与 up 为单个张量），"
                 f"用 sigmoid 选择，并将选中的权重归一化后乘以 {ink.get('expert_weights_scale')}"))
    rows.append(("专家权重类型", types + (f"。具有逐专家倍率（.scale）的层 {len(scaled)}：{', '.join(map(str, scaled))}" if scaled else "")))
    for g in ink["step_groups"]:
        p = g["pass"]
        what = f"第 {_span(*g['layers'])} 层的第 {p} 次" if p else f"第 {_span(*g['layers'])} 层"
        full = f"，全局层 {', '.join(map(str, g['full']))}" if g["full"] else ""
        rows.append((f"段 {_span(*g['steps'])}", f"{what}（llama.cpp 编号 {_span(*g['slots'])}，流 {', '.join(map(str, g['streams']))}{full}）"))
    rows.append(("gne 支持", "仅支持加载、信息、映射和对话。测量或改写内部的功能会写明理由并停止"))
    return rows


@gne_command(app, "info")
def info(c: Common, holder: dict,
         load: bool = typer.Option(True, "--load/--no-load", help="确认能否由 llama.cpp 加载（R6）")):
    """GGUF 元数据、arch 判定、警告、dequantize 可行性、chat template、bake 可行性。"""
    s = holder["session"] = c.session()
    d = s.info(load=load)
    m = d["meta"]
    b = d["bake"]
    rows = [
        ("file", f"{m['path']} ({m['file_size'] / 2**30:.2f} GiB)"),
        ("model_id", m["model_id"]),
        ("name / arch", f"{m['name']} / {m['arch']}"),
        ("n_layer / n_embd / n_ff", f"{m['n_layer']} / {m['n_embd']} / {m['n_ff']}"
         + ("（各层不同）" if m["n_ff_per_layer"] and len(set(m["n_ff_per_layer"])) > 1 else "")),
        ("n_vocab / n_expert", f"{m['n_vocab']} / {m['n_expert']}"),
        ("ffn_down 量化类型", m["ffn_down_qtype"]),
        ("output", "共享 token_embd（tied）" if m["tied_output"] else "output.weight"),
        ("post_ffw_norm / ffn_down.scale",
         f"{'有' if m['has_post_ffn_norm'] else '无'} / {'有' if m['ffn_down_scale'] else '无'}"),
        ("chat template", "有" if m["has_chat_template"] else "无"),
        # 足す押し方(add)を ffn_down.bias に焼く gne bake の可否。CHiPS の射影の焼き込み(headproj export --bake)とは別
        ("烘焙（把 add 写入 bias）", (f"可（{b['mode']}）" if b["supported"] else "不可") + f"：{b['reason']}（表：{b['checked_llama_cpp']}）"),
        ("统计", f"resid {'有' if d['stats']['resid'] else '无'}、act 层 {d['stats']['act_layers'] or '无'}"),
    ]
    rw = d.get("residual_writers")
    if rw:
        rows.append(("残差写入器", ", ".join(f"{k} {n}" for k, n in rw["counts"].items())
                     + ("（已通过计算图确认）" if rw["verified"] else "（由张量名推测）")))
    ink = m.get("inkling")
    if ink:                                          # Inkling 2(docs/inkling2.md)
        rows += _inkling_rows(ink)
    lc = d["llama_cpp"]
    if lc is not None:
        rows.append(("llama.cpp", f"可加载（n_layer {lc['n_layer']}{'（执行顺序的段数）' if ink else ''}, n_embd {lc['n_embd']}, "
                     f"n_vocab {lc['n_vocab']}）"
                     if lc["ok"] else f"无法加载：{lc['error']}（可能需要用新版 llama.cpp 重新构建，R6）"))
        lp = lc.get("loop") if lc["ok"] else None
        if lp:                                       # 同じ層を 2 回実行するモデル(docs/sensenova_loop.md)
            kind = {"official": "官方修改版", "guideboardlabs": "GuideboardLabs 版"}.get(lp.get("flavor"), "未知修改版")
            rows.append(("运行两次的层", f"{kind}。"
                         + ("两条流中的层残差：可读取" if lp.get("inner_resid", True)
                            else "两条流中的层残差：不可读取（third_party/sensenova-loop/official 的 0001 可读取）")
                         + "、control vector：" + ("可到达全部层" if lp["cvec_inner"]
                                                   else "无法到达两条流中的层（仅层 0～3、出口层、循环之后的层。third_party/sensenova-loop/guideboardlabs 的 0001 可到达）")
                         + "、第二次运行的层名称：" + ("有" if lp["per_visit_names"] else "无（使用所用修改版目录中的 0002 后可用）")
                         + "、改写：" + ("仅单元对应的运行" if lp["edits"] == "per_visit" else "两次运行")))
    sp = d.get("speed")
    if sp:
        rows.append(("GPU / CPU 层数", f"GPU {sp['gpu_layers']} / CPU {sp['cpu_layers']}、预计生成 {sp['decode_tok_s']:.0f} tok/s（单条）"
                     + ("、来自 gne bench 实测" if sp["source"] == "bench" else "、来自默认系数")))
    ds = (d.get("stats") or {}).get("dose_spread")
    if ds:
        rows.append(("残差偏斜", "统计来自 v0.9.0 之前，因此没有此项（用 gne stats resid 重新生成即可输出）" if ds.get("old")
                     else f"rel 强度 1 = 去掉最大的 {ds['top']} 个成分后大小的约 {ds['median']:.1f} 倍（层 3 及以后的中位数。最大 "
                          f"{ds['max']:.1f} 倍，层 {ds['max_layer']}）"))
    text = _table(rows)
    text += "".join(f"\n警告：{w}" for w in d["arch_warnings"]) or "\n无警告：dense FFN，神经元操控与 control vector 等价"
    if d.get("workflow"):
        from .estimate import fmt_seconds
        text += "\n大型模型流程（全量 lens、sweep 开销很大，因此从反向查找开始缩小范围）：" + "".join(
            f"\n  {i}. {w['step']}（约 {fmt_seconds(w['seconds'])}）" for i, w in enumerate(d["workflow"], 1))
    if rw and rw["warnings"]:
        text += "".join(f"\n投影消除：{w}" for w in rw["warnings"])
    return d, text, 0


@gne_command(app, "probe")
def probe(c: Common, holder: dict,
          list_names: bool = typer.Option(False, "--list-names", help="列出 cb_eval 可观测的张量名"),
          layer: Optional[int] = typer.Option(None, "--layer", help="只显示该层的名称"),
          prompt: str = typer.Option("Who are you?", "--prompt")):
    """cb_eval 可观测的张量名（执行一次 prefill）。"""
    from .capture import pick_act_name
    if not list_names:
        raise GneError("BAD_ARGS", "请加上 --list-names")
    s = holder["session"] = c.session()
    e = s.engine
    e.allow_names = True                             # 名前だけを見る(Inkling 2 でも使える。値は読まない)
    names = e.list_names(e.tokenize_prompt(e.render_chat([{"role": "user", "content": prompt}])))
    groups: dict[str, set[int]] = {}
    other = []
    for n in names:
        mt = re.fullmatch(r"(.+)-(\d+)", n)
        if mt:
            groups.setdefault(mt.group(1), set()).add(int(mt.group(2)))
        elif not re.fullmatch(r"node_\d+", n) and " (" not in n:
            other.append(n)
    act_layer = layer if layer is not None else e.n_layer // 2
    act = pick_act_name(names, act_layer)
    shown = sorted(x for x in names if layer is None or x.endswith(f"-{layer}"))
    payload = {"layer": layer, "names": shown, "groups": {k: sorted(v) for k, v in sorted(groups.items())},
               "act_name": act}
    if layer is not None:
        return payload, "\n".join(shown) + f"\n→ ffn_down 输入：{act or '未找到'}", 0
    lines = [f"各层名称（层范围，共 {e.n_layer} 层）："]
    for base in sorted(groups):
        ls = sorted(groups[base])
        rng = f"{ls[0]}..{ls[-1]}" if ls == list(range(ls[0], ls[-1] + 1)) else ",".join(map(str, ls))
        lines.append(f"  {base:<24} {rng}")
    lines.append("不属于任何层的名称：" + ", ".join(sorted(other)))
    lines.append(f"→ ffn_down 输入（层 {act_layer}）：{act or '未找到'}")
    return payload, "\n".join(lines), 0


@gne_command(app, "verify")
def verify(c: Common, holder: dict,
           layer: Optional[int] = typer.Option(None, "--layer", help="要验证的层（默认 n_layer/2）"),
           llama_completion: Optional[str] = typer.Option(None, "--llama-completion",
                                                          help="用于 V4 生成比较的 llama-completion（默认：build/ 或 PATH）"),
           hf_model: Optional[str] = typer.Option(None, "--hf-model", help="V5：HF 格式的模型目录"),
           hf_python: Optional[str] = typer.Option(None, "--hf-python", help="V5：带 torch 和 transformers 的 python"),
           bench: bool = typer.Option(True, "--bench/--no-bench", help="同时运行 V7 基准测试"),
           markdown: Optional[Path] = typer.Option(None, "--markdown", help="将结果表保存为 Markdown")):
    """Phase 0 的等价性和层对应测试全套（V1～V8）。"""
    from dataclasses import asdict
    from .bench import bench_markdown, run_bench
    from .verify import VResult, Verifier, find_llama_completion
    s = holder["session"] = c.session()
    lc = llama_completion or find_llama_completion()
    v = Verifier(s.engine, s.weights, layer=layer, seed=c.seed)
    steps = [("V1", v.v1_shapes), ("V2", v.v2_ffn_linearity), ("V3", v.v3_cvec_layer),
             ("V4", lambda: v.v4_direction_file(lc)), ("V5", lambda: v.v5_neuron_push(hf_model, hf_python)),
             ("V6", v.v6_attention_sink), ("V11", v.v11_gain), ("V12", v.v12_when_gen)]
    small = s.meta.file_size < 2 * 2**30                         # bake を 2 つ作るので、大きいモデルでは LoRA だけ
    steps += [("V13", lambda: v.v13_ablation(bake=small)),
              ("V14", v.v14_lora_vs_bake if small else
               lambda: VResult("V14", "投影消除的 LoRA 与 bake 一致性", "skip",
                               "2 GiB 以上的模型会跳过（可用 gne ablate --bake --verify 确认）"))]
    results, bench_result = [], None
    # 確かめる対象が無い検査は省く(失敗ではない)。MoE の検査は tests/test_change05.py と gne experts、残差の流れは V26
    why = {}
    if not s.engine.cvec_supported:
        why |= dict.fromkeys(("V3", "V4", "V12"), f"{s.meta.arch} 的图不读取 control vector")
    lp = s.engine.loop                               # 同じ層を 2 回実行するモデル: 2 本の流れの中の層の control vector が届くか
    if lp is not None and not s.engine.loop_inner_resid() and any(lp.inner(x) for x in (v.L, v.L + 1, v.L + 2)):
        from .loop import INNER_RESID_FIX, INNER_RESID_WHY
        raise GneError("ARCH_UNSUPPORTED", INNER_RESID_WHY + f"（--layer {v.L} 会在之后 2 层内读取残差）",
                       INNER_RESID_FIX + "。向 --layer 传入 0、51、52 等层时，即使未修改的 llama.cpp 也可以验证")
    if lp is not None and not s.engine.loop_cvec_reaches():
        hint = ("（请向 --layer 传入循环之外的层或出口层，或使用已修正为同时加到两条流上的 llama.cpp："
                "GuideboardLabs 版使用 third_party/sensenova-loop/guideboardlabs 的 0001。官方版会从一开始就加到两条流上）")
        if lp.inner(v.L):
            why |= dict.fromkeys(("V4", "V12"), f"层 {v.L} 是残差位于两条流中的层，此 llama.cpp 中 control vector 无法到达下一层{hint}")
        if any(lp.inner(x) for x in (v.L, v.L + 1, v.L + 2) if x < lp.n_layer):
            why["V3"] = f"层 {v.L}～{v.L + 2} 中有残差位于两条流中的层，此 llama.cpp 中 control vector 无法到达下一层{hint}"
    if s.meta.n_expert:
        why |= dict.fromkeys(("V2", "V11", "V13", "V14"), "这是全层 MoE。此检查假设使用 dense 的 ffn_down（MoE 通过 V24 和 gne experts 检查）")
    ink = s.weights.inkling is not None
    if ink:                                          # Inkling 2: 中を読む・書き換える検査は省く(トークン化の V8 だけ流す。docs/inkling2.md)
        why |= dict.fromkeys([vid for vid, _ in steps], "Inkling 2 尚不支持测量或改写内部的功能，因此跳过此检查")
    steps = [(vid, (lambda vid=vid, fn=fn: VResult(vid, "省略", "skip", why[vid]) if vid in why else fn())) for vid, fn in steps]
    if s.engine.hc_streams:
        steps.append(("V26", v.v26_hc_streams))
    from .postnorm import entry, writer_layers, writer_sums_vresult
    if writer_layers(s.weights) or (entry(s.meta.arch) or {}).get("mixer_out"):   # 捕捉の表を使うモデル: 名前と式の検算(v0.9.0)
        steps.append(("V27", lambda: writer_sums_vresult(s)))

    def show(r):
        results.append(r)
        c.human(f"[{r.status.upper():4}] {r.id} {r.title}: {r.detail}")

    for vid, fn in steps:
        try:
            show(fn())
        except Exception as ex:  # noqa: BLE001
            show(VResult(vid, "异常", "fail", repr(ex)))
    if bench and ink:
        show(VResult("V7", "基准测试", "skip", "Inkling 2 不支持 control vector，因此跳过"))
    elif bench and not s.engine.cvec_supported:
        show(VResult("V7", "基准测试", "skip", "不读取 control vector 的 arch"))
    elif bench:
        bench_result = run_bench(s.engine, layer=v.L, reps=5)
        show(VResult("V7", "基准测试", "info",
                     f"set_cvec+prefill {bench_result['set_plus_prefill_ms']:.1f} ms（其中重新预留 {bench_result['reserve_ms']:.1f} ms）、"
                     f"prefill {bench_result['prefill_ms']:.1f} ms、decode 1 step {bench_result['decode_step_ms']:.1f} ms、"
                     f"生成 128 tok×4 {bench_result['gen']['batch']['ms']:.0f} ms", bench_result))
    else:
        show(VResult("V7", "基准测试", "skip", "--no-bench"))
    show(v.v8_tokenize())
    n_fail = sum(not r.ok for r in results)
    if markdown:
        md = ["| ID | 结果 | 内容 |", "|---|---|---|"] + [f"| {r.id} | {r.status} | {r.detail.replace('|', '/')} |"
                                                       for r in results]
        markdown.write_text("\n".join(md) + "\n" + ("\n" + bench_markdown(bench_result) if bench_result else ""))
    payload = {"layer": v.L, "results": [json.loads(json.dumps(asdict(r), default=_json_default)) for r in results],
               "n_pass": len(results) - n_fail, "n_fail": n_fail}
    text = (f"\n{s.meta.name}({s.meta.model_id})：{len(results) - n_fail}/{len(results)} 通过"
            + (f"、{n_fail} 项未通过" if n_fail else ""))
    return payload, text, 1 if n_fail else 0


@gne_command(app, "bench")
def bench(c: Common, holder: dict,
          layer: Optional[int] = typer.Option(None, "--layer"),
          reps: int = typer.Option(10, "--reps"),
          gen_tokens: int = typer.Option(128, "--gen-tokens"),
          markdown: Optional[Path] = typer.Option(None, "--markdown", help="将 Markdown 表格追加到该文件")):
    """实测 set_cvec / prefill / decode / 生成（用于 docs/measurements.md）。结果也会保存到 <root>/bench/<model_id>.json，
    并用于估算任务耗时。"""
    from .bench import bench_markdown, run_bench
    s = holder["session"] = c.session()
    r = run_bench(s.engine, layer=layer, reps=reps, gen_tokens=gen_tokens, seed=c.seed)
    bp = s.store.root / "bench" / f"{s.meta.model_id}.json"           # 見積もり(CHANGE-03 C)が実測を使う
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(json.dumps(r, default=_json_default, ensure_ascii=False, indent=1))
    md = bench_markdown(r)
    if markdown:
        with open(markdown, "a") as fh:
            fh.write(md + "\n")
    return {"bench": json.loads(json.dumps(r, default=_json_default))}, md, 0


# --- stats ------------------------------------------------------------------------------------------------

_CORPUS = typer.Option(None, "--corpus", help="文本文件（默认：configs/corpus/default.txt）")
_TOKENS = typer.Option(None, "--tokens", help="使用的 token 数上限（从整个语料中等间隔选取）")
_LAYERS = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12")
_LAST = typer.Option(False, "--include-last-layer", help="也包含最后一层（用 logits_all 输出全部行，R5）")
_CHUNK = typer.Option(512, "--chunk-tokens", help="单个序列的 token 数")


@gne_command(stats_app, "resid", "stats resid")
def stats_resid(c: Common, holder: dict, corpus: Optional[Path] = _CORPUS, tokens: Optional[int] = _TOKENS,
                layers: str = _LAYERS, include_last_layer: bool = _LAST, chunk_tokens: int = _CHUNK):
    """计算并保存残差范数 ρ_L（position ≥ 1 的 ‖l_out-L‖ 中位数等）。"""
    s = holder["session"] = c.session()
    d = s.stats_resid(corpus=corpus, tokens=tokens, layers=parse_layers(layers),
                      include_last_layer=include_last_layer, chunk_tokens=chunk_tokens)
    st = d["stats"]
    rest = st.get("p50_rest") or [None] * len(st["layers"])
    rows = [f"  L{L:<3} p10 {a:8.2f}  p50 {b:8.2f}  p90 {q:8.2f}" + (f"  偏斜 {b / r:5.2f} 倍" if r else "")
            for L, a, b, q, r in zip(st["layers"], st["p10"], st["p50"], st["p90"], rest, strict=True)]
    text = (f"{d['path']}（{st['n_tokens']} token/层、语料 {d['corpus']['sha']}、{d['seconds']:.1f} 秒）\n"
            + "\n".join(rows)
            + "\n偏斜 = p50 ÷ 去掉最大的 8 个成分后大小的中位数（rel 强度 1 相当于去掉偏斜后大小的多少倍）")
    for w in s.warnings:
        if "集中" in w:
            text += f"\n警告：{w}"
    ds = s.dose_spread()
    if ds and ds.get("warn"):
        text += (f"\n警告：此模型中强度（rel）1 相当于去掉偏斜后大小的约 {ds['median']:.1f} 倍（偏斜较少的模型约"
                 "为 1.3 倍）。请从较弱的强度开始尝试")
    return d, text, 0


@gne_command(stats_app, "act", "stats act")
def stats_act(c: Common, holder: dict, corpus: Optional[Path] = _CORPUS, tokens: Optional[int] = _TOKENS,
              layers: str = _LAYERS, include_last_layer: bool = _LAST, chunk_tokens: int = _CHUNK):
    """计算并保存神经元激活值统计（|a| 的 absmax、q50/q99/q999、RMS、均值）。"""
    s = holder["session"] = c.session()
    d = s.stats_act(corpus=corpus, tokens=tokens, layers=parse_layers(layers),
                    include_last_layer=include_last_layer, chunk_tokens=chunk_tokens)
    rows = [f"  L{r['layer']:<3} {r['tensor_name']:<18} absmax 中位数 {r['absmax_median']:.3g}  "
            f"q999 中位数 {r['q999_median']:.3g}  rms 中位数 {r['rms_median']:.3g}" for r in d["layers"]]
    text = f"已保存 {len(d['layers'])} 层（语料 {d['corpus']['sha']}、{d['seconds']:.1f} 秒）\n" + "\n".join(rows)
    return d, text, 0


# --- steer / export / import / bake --------------------------------------------------------------------

_RECIPE = typer.Option(None, "--recipe", help="配方 YAML")
_UNIT = typer.Option(None, "--unit", help=("L:N:dose（例 14:8949:+1.0）、L:random:SEED:dose、gain 为 L:N:x2，方向为 "
        "L:dir:NAME:dose，注意力头为 L:Hh:xk（例 21:H7:x0），注意力头方向分量投影为 L:Hh:sS@NAME（例 "
        "33:H16:s6@evil），带键写入为 L:ffn:keyed:aα@NAME#KEY（例 "
        "19:ffn:keyed:a1@zundamon_endings#zundamon_endings，attention 为 "
        "L:attn:keyed:…）。可重复 "))
_WORKERS = typer.Option(None, "--workers", help="auto，或逗号分隔的名称：分发给 gne worker 并等待完成（CHANGE-03 B）")
_YES = typer.Option(False, "--yes", help="估算超过 30 分钟时仍继续运行")
_BUDGET = typer.Option(None, "--budget", help="时间预算（30m、2h、90s）。会缩小候选或窗口以适配预算")
_DOSE_UNIT = typer.Option(None, "--dose-unit", help="rel / absmax / raw（默认使用配方值；指定 --unit 时为 rel）")
_SCALE = typer.Option(1.0, "--scale", help="乘以所有单元 dose 的系数")
_ABLATE = typer.Option(None, "--ablate", help="方向投影消除（§6.17）：NAME、NAME@层、NAME:倍率（例 evil@10:0.5）。以 LoRA 应用")
_LORA_WHEN = typer.Option("all", "--lora-when", help="应用 LoRA（gain、proj、keyed、nw 等）的位置：all（默认，所有位置）/ prompt（仅在读取提示词期间）/ reply（仅生成的 token）")
_WHEN = typer.Option(None, "--when", help="施加位置（§6.15）：all / gen / assistant / after:<字符串> / ramp:<a>-<b>。默认使用配方值（没有则为 all）")
_TEMP = typer.Option(None, "--temperature", help="采样温度。指定任一采样值，或配方含 sampling 时启用采样"
                                                 "（缺少的值取配方 sampling，否则取 llama-server 默认值）。仅设为 0 时使用 greedy")
_TOP_K = typer.Option(None, "--top-k", help="采样 top-k（0 表示不截断）")
_TOP_P = typer.Option(None, "--top-p", help="采样 top-p")
_MIN_P = typer.Option(None, "--min-p", help="采样 min-p")
_PRES = typer.Option(None, "--presence-penalty", help="采样 presence penalty（从本次回复已出现 token 的 logit 中扣除）")
_SSEED = typer.Option(None, "--sample-seed", help="采样随机种子（默认每次都随机）")
_GREEDY = typer.Option(False, "--greedy", help="即使配方含 sampling 也使用 greedy 生成")


def _sampling(recipe, greedy, temperature, top_k, top_p, min_p, presence_penalty, sample_seed):
    """将 CLI 值与配方 sampling 转为 engine.Sampling（greedy 时为 None）。"""
    import random

    from .engine import Sampling
    from .steer import sampling_values
    given = {k: v for k, v in (("temperature", temperature), ("top_k", top_k), ("top_p", top_p), ("min_p", min_p),
                               ("presence_penalty", presence_penalty)) if v is not None}
    if greedy:
        if given or sample_seed is not None:
            raise GneError("BAD_ARGS", "--greedy 不能与采样值同时使用")
        return None
    base = recipe.sampling if recipe is not None else None
    if not given and sample_seed is None and base is None:
        return None
    if set(given) == {"temperature"} and given["temperature"] <= 0:
        return None
    vals = sampling_values(given, base=base, seed=False)
    return Sampling(**vals, seed=sample_seed if sample_seed is not None else random.randrange(2 ** 31))


def _sampling_text(sp) -> str:
    if sp is None:
        return "greedy"
    return (f"采样（温度 {sp.temperature:g}、top-k {sp.top_k}、top-p {sp.top_p:g}、min-p {sp.min_p:g}、"
            f"presence {sp.presence_penalty:g}、seed {sp.seed}）")


@gne_command(app, "steer")
def steer(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
          dose_unit: Optional[str] = _DOSE_UNIT, scale: float = _SCALE,
          prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="用户输入"),
          system: Optional[str] = typer.Option(None, "--system", help="system 提示词"),
          max_tokens: int = typer.Option(128, "--max-tokens"),
          compare: bool = typer.Option(False, "--compare", help="同时列出无干预生成（采样时使用相同 seed）"),
          when: Optional[str] = _WHEN, ablate: Optional[str] = _ABLATE,
          temperature: Optional[float] = _TEMP, top_k: Optional[int] = _TOP_K, top_p: Optional[float] = _TOP_P,
          min_p: Optional[float] = _MIN_P, presence_penalty: Optional[float] = _PRES,
          sample_seed: Optional[int] = _SSEED, greedy: bool = _GREEDY,
          contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集 YAML：用其 validate 测量效果，并与随机对照配方比较（null_pct）"),
          random_controls: int = typer.Option(16, "--random-controls", help="--contrast：对照配方（同等大小的随机方向）数量"),
          contrast_sample: bool = typer.Option(False, "--contrast-sample", help="--contrast：不用 greedy，而用配方采样（可由 --temperature 等覆盖）生成。无干预、配方和对照使用相同随机数"),
          contrast_seeds: int = typer.Option(4, "--contrast-seeds", help="--contrast-sample：每个提示词的数量"),
          contrast_tokens: int = typer.Option(64, "--contrast-tokens", help="--contrast：生成长度"),
          contrast_prompts: Optional[Path] = typer.Option(None, "--contrast-prompts", help="--contrast：替换验证提示词的 YAML（字符串列表；若为对照集，也可用 reactivity 的 with 或 user_prompts）"),
          audio: Optional[list[Path]] = typer.Option(None, "--audio", help="将音频文件（wav / mp3 / flac）作为用户发言。若指定 --prompt，会在音频后追加文字。需要 mmproj"),
          lora_when: str = _LORA_WHEN,
          first_token: Optional[str] = typer.Option(None, "--first-token", help="让回复从指定 token 开始并继续生成（文本或 #<ID>。无干预和配方均适用。例如 '◇'。用于定位问题。输出包含指定的 token）")):
    """用配方或单次指定回答提示词（默认 greedy，逐条生成）。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, scale=scale, when=when, ablate=ablate)
    sp = _sampling(r, greedy, temperature, top_k, top_p, min_p, presence_penalty, sample_seed)
    if prompt is None and contrast is None and not audio:
        raise GneError("BAD_ARGS", "需要 --prompt 或 --audio 或 --contrast")
    if prompt is not None or audio:
        d = s.steer(r, prompt=prompt, system=system, max_tokens=max_tokens, compare=compare, sampling=sp, lora_when=lora_when,
                    audio=audio, first_token=first_token)
    else:                                       # --contrast だけ: 生成はせず、対照集合での効果だけを測る
        vecs, details = s.vectors(r)
        d = {"messages": [], "recipe": r.to_dict(), "units": details, "layer_norms": s._norms(vecs), "when": r.when,
             "sampling": None, "baseline": None, "steered": None, "differs": None}
    if contrast is not None:
        csp = None
        if contrast_sample:                       # レシピを詰めたときの条件に合わせる。seed は固定(既定 0)で、同じ乱数で比べる
            from .engine import Sampling
            from .steer import SAMPLING_PRESETS, sampling_values
            given = {k: v for k, v in (("temperature", temperature), ("top_k", top_k), ("top_p", top_p), ("min_p", min_p),
                                       ("presence_penalty", presence_penalty)) if v is not None}
            vals = sampling_values(given, base=r.sampling or SAMPLING_PRESETS["common"], seed=False)
            csp = Sampling(**vals, seed=sample_seed if sample_seed is not None else 0)
        d["behavior"] = s.behavior_null(r, contrast, random_controls=random_controls, max_tokens=contrast_tokens,
                                        sampling=csp, seeds=contrast_seeds, prompts=contrast_prompts)
    parts = [f"单元（{r.dose_unit}、位置 {r.when}、{_sampling_text(sp)}）：\n" + (_units_text(d["units"]) or "  无")
             + (f"\n  {r.ablate.label()}（LoRA）" if r.ablate else "")]
    if d["baseline"] is not None:
        parts.append(f"── 无干预 ──（{d['baseline']['finish']}, {d['baseline']['n_gen']} tok）\n{d['baseline']['text']}")
    label = ", ".join([u.label() for u in r.units] + ([r.ablate.label()] if r.ablate else []))
    if d["steered"] is not None:
        parts.append(f"── 干预：{label} ──（{d['steered']['finish']}, {d['steered']['n_gen']} tok）\n{d['steered']['text']}")
    if d["differs"] is not None:
        parts.append("与无干预的差异：" + ("有" if d["differs"] else "无（相同列）"))
    b = d.get("behavior")
    if b is not None:
        cs = b["ctrl"]
        how = (f"采样（温度 {b['sampling']['temperature']:g}、seed {b['sampling']['seed']}）× {b['seeds']} 条"
               if b.get("sampling") else "greedy")
        line = (f"对照集上的效果（{b['mode']}、{b['n_prompts']} 个提示词 × {how} = {b.get('n_samples', b['n_prompts'])} 条、"
                f"{b.get('max_tokens', 64)} 个 token、位置 {b['when']}）：一致率 {b['base_rate']:.2f} → "
                f"{b['rate']:.2f}（效果 {b['effect']:+.2f}）\n  例：{b['sample'][:160]!r}")
        if b["random_controls"]:
            line += (f"\n  随机对照 {b['random_controls']} 条：效果 p50 {cs['p50']:+.2f}、p95 {cs['p95']:+.2f}、"
                     f"最大 {cs['max']:+.2f} → null_pct {b['null_pct']:.2f}"
                     + ("" if b["null_pct"] is not None and b["null_pct"] >= 0.95 else "（低于 0.95：无法与对照区分）"))
        else:
            line += "\n  无对照（既没有 add 单元也没有 ablate 的配方）"
        parts.append(line)
    return d, "\n\n".join(parts), 0


_EXT = {"cvec": ".cvec.gguf", "npz": ".npz", "json": ".json", "safetensors": ".safetensors"}


@gne_command(app, "export-cvec")
def export_cvec(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                dose_unit: Optional[str] = _DOSE_UNIT, scale: float = _SCALE,
                out: Optional[Path] = typer.Option(None, "--out", "-o", help="输出文件（默认 <root>/export/<配方名>.*）"),
                fmt: str = typer.Option("cvec", "--format", help="cvec / npz / json / safetensors"),
                verify: bool = typer.Option(False, "--verify", help="用 llama-completion --control-vector 比较 greedy 输出"),
                verify_prompt: str = typer.Option("Who are you?", "--verify-prompt"),
                llama_completion: Optional[str] = typer.Option(None, "--llama-completion")):
    """配方 → control vector GGUF（供 llama-cli / llama-server 的 --control-vector 使用）。也支持其他格式。"""
    if fmt not in _EXT:
        raise GneError("BAD_FORMAT", f"--format {fmt!r} 必须是 cvec / npz / json / safetensors 之一")
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, scale=scale)
    path = out or s.store.export_dir() / f"{r.name or 'units'}{_EXT[fmt]}"
    d = s.export_cvec(r, path, fmt=fmt, verify=verify, verify_prompt=verify_prompt, llama_completion=llama_completion)
    text = f"{d['path']}（{fmt}、层 {', '.join(d['layer_norms'])}）\n" + _units_text(d["units"])
    if d.get("llama_server_args"):
        text += f"\n配方采样设置（不会写入 cvec，需在 llama-server 侧附加）：{d['llama_server_args']}"
    v = d["verify"]
    if v:
        text += (f"\n上游工具复现（{Path(v['tool']).name}、greedy {v['n_tokens']} 个 token）："
                 f"{'一致' if v['match'] else '不一致'}、与无干预的差异：{'有' if v['differs_from_baseline'] else '无'}")
        if not v["match"]:
            text += f"\n  gne:   {v['ours']!r}\n  llama: {v['theirs']!r}"
    return d, text, 0 if not v or v["match"] else 1


@gne_command(app, "import-cvec")
def import_cvec(c: Common, holder: dict, file: Path = typer.Argument(..., help="control vector GGUF"),
                source: str = typer.Option("exact", "--source", help="exact / generator（修正 llama-cvector-generator 的 1 层偏移）"),
                name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用文件名）")):
    """将现有 control vector GGUF 导入为方向（供反向查找，<root>/reverse/<model_id>/）。"""
    if source not in ("exact", "generator"):
        raise GneError("BAD_ARGS", "--source 必须是 exact 或 generator")
    s = holder["session"] = c.session()
    d = s.import_cvec(file, source=source, name=name)
    text = f"{d['path']}(source={source})\n" + "\n".join(f"  L{L}: ‖v‖={n:.2f}" for L, n in d["layer_norms"].items())
    return d, text, 0


@gne_command(app, "bake")
def bake(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
         dose_unit: Optional[str] = _DOSE_UNIT, scale: float = _SCALE,
         in_path: Optional[Path] = typer.Option(None, "--in", help="原始 GGUF（默认 --model）"),
         out: Path = typer.Option(..., "--out", help="烧制后 GGUF 的输出位置"),
         verify: bool = typer.Option(False, "--verify", help="比较烧制 GGUF 与 原模型 + cvec 的 greedy 输出（V9）"),
         verify_prompt: str = typer.Option("Who are you?", "--verify-prompt")):
    """将配方烧制为 FFN 偏置（blk.L.ffn_down.bias）的 GGUF（仅支持的 arch）。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in 与 --model 指向不同文件")
    s = holder["session"] = c.session(in_path)
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, scale=scale)
    d = s.bake(r, out, verify=verify, verify_prompt=verify_prompt)
    rep, v = d["report"], d["verify"]
    text = (f"{rep['dst']}（{rep['arch']}、mode={rep['mode']}、新增 {rep['added'] or '无'}、累加 {rep['modified'] or '无'}）\n"
            + _units_text(d["units"]))
    ok = True
    if v:
        verdict = "完全一致" if v["exact"] else ("通过（仅有细微分叉）" if v["match"] else "不一致")
        text += (f"\n验证（greedy {v['n_tokens']} 个 token）：与原模型 + cvec {verdict}"
                 + (f"、{v['summary']}、下一 token KL {v['kl_next']:.2e}" if v["kl_next"] is not None else "")
                 + f"、与无干预的差异：{'有' if v['differs_from_baseline'] else '无'}")
        ok = v["differs_from_baseline"] and (v["match"] or not v["ours"])
    return d, text, 0 if ok else 1


@gne_command(app, "gain")
def gain(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
         scale: float = _SCALE,
         out: Optional[Path] = typer.Option(None, "--out", "-o", help="输出（默认 <root>/export/<配方名>.lora.gguf；--bake 时为 -gain.gguf）"),
         bake: bool = typer.Option(False, "--bake", help="不生成 LoRA，而生成改写 W_up 的 GGUF"),
         in_path: Optional[Path] = typer.Option(None, "--in", help="--bake 的原始 GGUF（默认 --model）"),
         requant: str = typer.Option("auto", "--requant", help=("--bake 的写入方式: auto(能写补丁时写缩放补丁，不能写时为 q8_0。包含 keyed 时按张量处理：原本为 Q8_0 的保持 Q8_0，其余为 "
        "f16。仅对保持 Q8_0 时编辑的 1 成以上会被舍入抹掉的张量用 f16)/ patch / q8_0 / f16 / keep(原为 "
        "F32、F16、BF16 时保持该类型。专家张量 ffn_down_exps 保持原类型，不编辑的专家保持字节不变。K-quant、IQ 的专家为 q8_0) ")),
         key: Optional[str] = typer.Option(None, "--key", help="省略 #KEY 的 keyed 单元的键(由 gne direction key 创建)"),
         direction: Optional[str] = typer.Option(None, "--direction", help="省略 @NAME 的 proj、keyed 单元的方向"),
         strip_meta: bool = typer.Option(False, "--strip-meta", help="供他人使用的版本：不保留 gne 的记录（gne.* 元数据、配方、名称标记）。对 LoRA 也不写入可识别原始模型的值（原始模型标识符、名称字段中的原始模型名和配方名），名称字段由 --name 指定（省略时为 adapter）"),
         name: Optional[str] = typer.Option(None, "--name", help="LoRA 的名称字段（general.name）。省略时为「<原始模型名> gain <配方名>」，使用 --strip-meta 时为 adapter。不能与 --bake 同用")):
    """将 gain 单元（如 L:N:x2，把输出放大 k 倍；注意力头为 L:Hh:xk）导出为 LoRA 适配器 GGUF 或改写 GGUF（§6.16）。
    头部方向分量的投影（proj）和键控写入（keyed、CHANGE-07）也会进入同一 LoRA / 烧录。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in 与 --model 指向不同文件")
    s = holder["session"] = c.session(in_path)
    r = s.recipe(units=unit, path=recipe, scale=scale, default_key=key, default_direction=direction)
    out = out or s.default_export_path(r, bake=bake, kind="gain")
    d = s.gain(r, out, bake=bake, requant=requant, strip_meta=strip_meta, name=name)
    if bake:
        text = f"{d['path']}({d['bytes'] / 1e6:.1f} MB)、改写: " + ", ".join(_mod_text(m) for m in d["modified"])
        if d.get("method") == "patch":
            text += f"\n缩放补丁（{d['patch_bytes'] / 1e3:.1f} KB，量化保持不变）。应用的操作位于 {d['path']}.patch.json"
        text += "".join("\n" + ln for ln in _keyed_export_lines(d))
    else:
        rows = ([f"  L{L}: " + ", ".join(f"N{int(n)} ×{k:g}" for n, k in nk) for L, nk in (d.get("layers") or {}).items()]
                + [f"  L{L}: " + ", ".join(f"H{int(h)} ×{k:g}" for h, k in hk) for L, hk in (d.get("heads") or {}).items()]
                + [f"  L{L}: " + ", ".join(f"H{int(h)} s{sv:g}@{dn}" for h, sv, dn in x["heads"])
                   + f"（方向分量投影，秩 {x['rank']}{'' if x['folded'] else '，方向混杂，无法折叠为秩 1'}）"
                   for L, x in (d.get("proj_layers") or {}).items()]
                + [f"  L{L}: " + ", ".join(f"N{int(n)} s{sv:g}@{dn}" for n, sv, dn in x["neurons"])
                   + f"（神经元的方向分量投影、ffn_down 的秩 {x['rank']}{'' if x['folded'] else '，方向混杂，无法折叠为秩 1'}）"
                   for L, x in (d.get("proj_neuron_layers") or {}).items()]
                + _keyed_export_lines(d)
                + [f"  query 操作：{p}" for p in (d.get("query_loras") or [])])
        text = (f"{d['path']}({d['bytes'] / 1e6:.2f} MB、LoRA)" + "".join("\n" + r for r in rows)
                + "\n用法：llama-cli -m <model> --lora " + d["path"])
    return d, text, 0


def _mod_text(m) -> str:
    """焼き込みで書き換えたテンソル 1 つ(分割の焼き込みは名前だけ)。keyed・proj は量子化し直しで失った分も出す。"""
    if isinstance(m, str):
        return m
    s = f"{m['tensor']}({m.get('from', m.get('type', '?'))} → {m.get('to', '?')}"
    if m.get("experts") is not None:            # 専門家の 3 次元テンソル(keyed の expert:e、CHANGE-07)
        s += "、专家 " + ",".join(f"E{e}" for e in m["experts"])
        s += "，其他专家" + ("保持字节不变" if m.get("untouched") == "raw" else f"转换({m.get('untouched')})")
        if m.get("bytes_to") is not None and int(m["bytes_to"]) != int(m.get("bytes_from", m["bytes_to"])):
            s += f"、{int(m['bytes_from']) / 1e6:.1f} → {int(m['bytes_to']) / 1e6:.1f} MB"
    if m.get("requant_error") is not None:
        s += f"，舍入损失占编辑的 {m['requant_error'] * 100:.1f}%"
    if m.get("edit_kept") is not None:
        s += f"，保留的编辑 {m['edit_kept'] * 100:.1f}%"
    if m.get("fallback"):
        s += "，Q8_0 下编辑会被淹没，因此用 F16"
    return s + ")"


def _keyed_export_lines(d: dict, *, requant_line: bool = True) -> list[str]:
    """gain・headproj export の結果の keyed の行(CHANGE-07): 層ごとの書き込み先と階数(= その層の鍵の数)・鍵・方向と、
    焼き込みなら量子化し直しで失った分の最大(requant_line)。"""
    lines = []
    for L, x in (d.get("keyed_layers") or {}).items():
        tens = ", ".join(f"{n} 阶数 {r}" for n, r in x["tensors"].items())
        lines.append(f"  L{L}: 带键写入 {tens}(键 {', '.join(x['keys'])}、方向 {', '.join(x['directions'])})")
    err, kept = d.get("requant_error_max"), d.get("edit_kept_min")
    if requant_line and d.get("keyed_layers") and err is not None:
        bad = (kept < 0.9) if kept is not None else err > 0.5     # 残った編集の割合で見る(無ければ丸めのずれ)
        lines.append(f"  重新量化损失最大为编辑大小的 {err * 100:.1f}%"
                     + (f"，保留的编辑最小为 {kept * 100:.1f}%" if kept is not None else "")
                     + ("(编辑被舍入淹没。请使用 --requant f16 或 auto，或用 LoRA 分发)" if bad else ""))
    return lines


def _doses(text: str) -> list[float]:
    try:
        return [float(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise GneError("BAD_ARGS", f"--doses {text!r} 必须是逗号分隔的数值（例 0,0.5,1）") from e


@gne_command(app, "eval")
def eval_cmd(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
             dose_unit: Optional[str] = _DOSE_UNIT,
             doses: Optional[str] = typer.Option(None, "--doses", help="作用于整个配方的倍率（必定包含 0 = 无干预）。默认 0,0.25,0.5,0.75,1，"
                                                                     "Inkling 2 为 0,1）"),
             suite: Optional[Path] = typer.Option(None, "--suite", help="任务集 YAML（默认 configs/eval/default.yaml）"),
             items: Optional[str] = typer.Option(None, "--items", help="Inkling 2：问题数量 exact,format,mix,persona（默认 8,4,4,4。all 表示全部。"
                                                                    "等间隔抽取）"),
             reasoning_tokens: Optional[int] = typer.Option(None, "--reasoning-tokens",
                                                            help="Inkling 2、带思考：思考上限（token，默认 512）。让思考与回答合计写到上限 + 回答长度"),
             thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="带思考 / 不带思考渲染（<think> 形式的模型。省略则使用模型默认：聊天模板默认思考的形式（Qwen3.x、Bonsai 2.5）为带思考，否则不带思考）"
                                                     "。带思考时与 Inkling 2 相同，读取回复的指标在 </think> 之后的回答上测量（问题数和倍率的默认值也相同）"),
             reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="思考量（聊天模板的 reasoning_effort。Bonsai 2.5 为 xhigh / medium / low。省略则使用模板默认值）"),
             when: Optional[str] = _WHEN, lora_when: str = _LORA_WHEN,
             judge_model: Optional[Path] = typer.Option(None, "--judge-model", help="用于人格评分的另一个 GGUF（可选）"),
             judge_target: Optional[str] = typer.Option(None, "--judge-target", help="要评分的目的人格（例 'a yandere anime girl'）"),
             name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用配方名）"),
             ablate: Optional[str] = _ABLATE,
             compare_ablation: Optional[str] = typer.Option(None, "--compare-ablation",
                                                            help="并列比较方向 NAME 的“消除上位神经元（gain ×0）”与“消除方向”（§6.17）"),
             top_neurons: int = typer.Option(20, "--top-neurons", help="--compare-ablation 消除的神经元数量"),
             from_layer: Optional[int] = typer.Option(None, "--from-layer", help="--compare-ablation：消除在哪一层测得的 r"),
             random_controls: int = typer.Option(0, "--random-controls", help="在每个倍率下也测量 N 个同等大小的随机对照配方（0 = 无）"),
             reactivity: Optional[Path] = typer.Option(None, "--reactivity", help="同时测量反应性的对照集 YAML（reactivity 对和 validate.match）"),
             head_controls: int = typer.Option(0, "--head-controls", help="--reactivity：将注意力头替换为相同 k 的随机头的对照数量"),
             control_pool: str = typer.Option("before", "--control-pool", help="proj 的对照注意力头总体：before（测量投影值的层之前的全部注意力头）/ same-layers（同一层，严格对照）"),
             compare_methods: bool = typer.Option(False, "--compare-methods", help="与 proj 配方使用同一方向，在效果对齐后比较全层投影、注意力头方向分量、注意力头整体倍率和神经元消除（CHANGE-06 F.3）"),
             match_effect: Optional[float] = typer.Option(None, "--match-effect", help="--compare-methods：对齐用的 A 侧投影值（省略则使用此配方的水平）"),
             score_layer: Optional[int] = typer.Option(None, "--score-layer", help="--compare-methods：测量投影值的层"),
             alloc: Optional[str] = typer.Option(None, "--alloc", help="按注意力头数量评估 gne heads allocate 的结果（名称或路径）中的各组（CHANGE-06 F.4）"),
             n_heads: Optional[str] = typer.Option(None, "--n-heads", help="--alloc：要评估的注意力头数量（例 6,5,4,3）"),
             direction_metrics: bool = typer.Option(True, "--direction-metrics/--no-direction-metrics",
                                                    help="使用方向的配方还会测量方向指标（投影值下降幅度、偏移、判定一致率）"),
             dir_max_examples: int = typer.Option(64, "--dir-max-examples", help="方向指标读取的问题数量（A、B 各自。0 = 全部）"),
             keyed: bool = typer.Option(True, "--keyed/--no-keyed",
                                        help="对包含 keyed 单元的配方，还会测量 eval 的选择性(写入位置、不希望写入位置的残差变化)、方式比较、与比较用键(打乱标签后用相同步骤创建的键)的比较"),
             keyed_contrast: Optional[str] = typer.Option(None, "--keyed-contrast",
                                                          help="keyed: 创建键所用的对照集(configs/contrast/ 的名称或路径)。省略时，若创建方向所用的对照集与键相同则使用它"),
             keyed_examples: int = typer.Option(8, "--keyed-examples", help="keyed: 每组对话读取的数量(0 = 全部)"),
             keyed_pseudo: int = typer.Option(8, "--keyed-pseudo", help="keyed: 用于比较 eval 选择性的比较用键数量(最多为键文件中比较用键的数量)"),
             keyed_subset: Optional[str] = typer.Option(None, "--keyed-subset",
                                                        help="keyed: 读取的样本 even / odd / all(默认为键创建时的相反侧)"),
             keyed_match: bool = typer.Option(True, "--keyed-match/--no-keyed-match",
                                              help="keyed: 在方式比较中，将 add、gain、proj 的大小在写入位置与 keyed 对齐(省略则更快)"),
             yes: bool = _YES):
    """副作用检查：逐倍率测量能力（exact / format）、ppl、语言混入、人格变化量，并给出可发布的倍率（§6.14）。"""
    s = holder["session"] = c.session()
    if compare_ablation:
        if unit or recipe or ablate:
            raise GneError("BAD_ARGS", "--compare-ablation 不能与配方（--recipe / --unit / --ablate）一起使用")
        d = s.eval_compare_ablation(compare_ablation, top=top_neurons, from_layer=from_layer, doses=_doses(doses),
                                    suite=suite, when=when)
        lines = [f"消除比较 {d['direction']}（r 来自 L{d['from_layer']}、上位 {d['top']} 个神经元 vs 方向、{d['seconds']:.0f} 秒）→ {d['path']}",
                 f"行为判定：{d['match'] or '—'}（无干预一致率 {format(d['base_rate'], '.2f') if d['base_rate'] is not None else '—'}）",
                 f"  {'方法':<9} {'倍率':>5} {'一致率':>6} {'下降':>6} {'KL(B)':>7} {'能力下降':>8} {'ppl恶化':>8} {'混入':>6}"]
        for r_ in d["rows"]:
            f2 = lambda x, fmt: "—" if x is None else format(x, fmt)  # noqa: E731
            lines.append(f"  {('神经元' if r_['method'] == 'neurons' else '方向'):<9} {r_['dose']:>5g} {f2(r_['rate'], '.2f'):>6} "
                         f"{f2(r_['rate_drop'], '+.2f'):>6} {f2(r_['kl_b'], '.3f'):>7} {r_['capability_drop_pt']:>7.1f}pt "
                         f"{r_['ppl_worse_pct']:>+7.1f}% {r_['mix_increase'] * 100:>+5.2f}%" + ("  可发布" if r_["shippable"] else ""))
        lines.append("已消除神经元：" + ", ".join(f"L{x['layer']} N{x['neuron']}({x['cos']:+.2f})" for x in d["neurons"][:10])
                     + (" …" if len(d["neurons"]) > 10 else ""))
        return d, "\n".join(lines), 0
    if alloc:                                            # CHANGE-06 F.4: ヘッド数の削減曲線
        d = s.eval_alloc_curve(alloc, n_heads=_ints(n_heads), suite=suite, when=when, random_controls=random_controls,
                               name=name)
        lines = [f"注意力头数量削减曲线 {d['name']}（方向 {d['direction']}、L{d['score_layer']}、目标 {d['target']:g}、"
                 f"{d['seconds']:.0f} 秒）→ {d['path']}",
                 f"  {'数量':>3} {'最大s':>6} {'剩余':>5} {'能力下降':>8} {'ppl恶化':>8} {'混入':>6} {'下降':>7} {'B正交':>7} {'一致率':>6}"]
        for r_ in d["rows"]:
            lines.append(f"  {r_['n_heads']:>3} {r_['s_max']:>6.2f} {r_['remain']:>5} {r_['capability_drop_pt']:>7.1f}pt "
                         f"{r_['ppl_worse_pct']:>+7.1f}% {r_['mix_increase'] * 100:>+5.2f}% {_f(r_.get('dir_drop_a'), '+7.2f')} "
                         f"{_f(r_.get('drift_orth_b'), '7.4f')} {_f(r_.get('rate'), '6.2f')}"
                         + ("  ← allocate 推荐" if r_["recommended"] else ""))
        return d, "\n".join(lines), 0
    r = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, ablate=ablate)
    if compare_methods:                                  # CHANGE-06 F.3
        d = s.eval_compare_methods(r, match_effect=match_effect, score_layer=score_layer, top_neurons=top_neurons,
                                   suite=suite, when=when, name=name)
        lines = [f"方式比较 {d['name']}（方向 {d['direction']}、将 L{d['score_layer']} 的 A 侧投影值对齐到 {d['target']:.2f}。无干预 A {d['base_score_a']:.2f} / B {d['base_score_b']:.2f}、{d['seconds']:.0f} 秒）→ {d['path']}",
                 f"  {'方式':<10} {'α':>6} {"A侧投影值":>7} {'B正交':>7} {'能力下降':>8} {'ppl恶化':>8} {'混入':>6} {'一致率':>6}"]
        for r_ in d["rows"]:
            if r_.get("excluded"):
                lines.append(f"  {r_['method']:<10} 排除：{r_['excluded']}")
                continue
            lines.append(f"  {r_['method']:<10} {r_['alpha']:>6.3f} {r_['score_a']:>7.2f} {r_['drift_orth_b']:>7.4f} "
                         f"{r_['capability_drop_pt']:>7.1f}pt {r_['ppl_worse_pct']:>+7.1f}% {r_['mix_increase'] * 100:>+5.2f}% "
                         f"{_f(r_['rate'], '6.2f')}" + ("  可发布" if r_["shippable"] else ""))
        lines.append("在同一 A 侧投影值水平下比较的副作用。报告应主要采用判定一致率（外部可见指标）")
        return d, "\n".join(lines), 0
    dz = _doses(doses) if doses else None
    _gate(s, "eval", {"doses": dz, "suite": suite, "when": when, "random_controls": random_controls, "items": items,
                      "reasoning_tokens": reasoning_tokens,
                      "recipe": r, "keyed_metrics": keyed, "keyed_contrast": keyed_contrast,      # keyed の選択性の分も見積もる
                      "keyed_examples": keyed_examples or None, "keyed_pseudo": keyed_pseudo, "keyed_match": keyed_match,
                      "keyed_subset": keyed_subset}, yes, None)
    d = s.eval(r, doses=dz, suite=suite, when=when, lora_when=lora_when, judge_model=judge_model, judge_target=judge_target,
               name=name, random_controls=random_controls, reactivity=reactivity, head_controls=head_controls,
               control_pool=control_pool, direction_metrics=direction_metrics, dir_max_examples=dir_max_examples or None,
               keyed_contrast=keyed_contrast, keyed_metrics=keyed, keyed_examples=keyed_examples or None,
               keyed_match=keyed_match, keyed_pseudo=keyed_pseudo, keyed_subset=keyed_subset,
               **({"items": items, "reasoning_tokens": reasoning_tokens} if items is not None or reasoning_tokens is not None else {}),
               **({"thinking": thinking} if thinking is not None else {}),
               **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}))
    th = d["suite"]["thresholds"]
    nc = d.get("random_controls") or 0
    head = f"{'倍率':>5} {'能力':>6} {'下降pt':>6} {'ppl':>8} {'恶化%':>7} {'混入':>6} {'新词':>5} {'d4':>5} {'截断':>4}"
    if d["judge"]:
        head += f" {'judge':>5}"
    if nc:
        head += f" │ {'对照新词p95':>10} {'null':>5} {'对照下降p50':>10} {'对照恶化p50':>10}"
    rcd = d.get("reactivity")
    if rcd:
        head += f" │ {'有':>5} {'无':>5} {'反应性':>6}" + (f" {'对照p95':>7} {'null':>5}" if rcd["head_controls"] else "")
    dmx = d.get("direction_metrics")
    if dmx:                                              # CHANGE-06 F.1: 方向への射影の値と直交成分のずれ
        head += f" │ {'下降':>7} {'A正交':>7} {'B正交':>7}" + (f" {'一致率':>6}" if dmx.get("behavior") else "") \
            + (f" {'null':>5}" if nc else "")
    inkd = d.get("inkling")
    if inkd:                                             # Inkling 2: 壊れた返事(空・思考の途中で切れた・ループ・回答が切れた)と回答の読み込み
        head += f" │ {'空':>3} {'思考截断':>5} {'循环':>5} {'回答截断':>5} {'思考':>5} {'回复lp下降':>9}"
    kd = d.get("keyed")                                  # CHANGE-07 E: 結果の keyed(方式の比較・比較用の鍵、または skipped)
    ksel = any((row.get("keyed") or {}).get("selectivity") is not None for row in d["rows"])
    knull = ksel and any((row.get("keyed") or {}).get("null_pct") is not None for row in d["rows"])
    if ksel:                                             # 行の keyed: 目的の層の eval の選択性(比較用の鍵の対照があれば null)
        head += f" │ {'选择性':>7}" + (f" {'null':>5}" if knull else "")
    lines = [head]
    for row in d["rows"]:
        pm = row["persona"]
        line = (f"{row['dose']:>5g} {row['capability'] * 100:>5.1f}% {row['capability_drop_pt']:>6.1f} "
                f"{row['ppl_mean']:>8.2f} {row['ppl_worse_pct']:>+6.1f}% {(row['mix_zh'] + row['mix_other']) * 100:>5.2f}% "
                f"{pm['novelty']:>5.2f} {pm['distinct4']:>5.2f} {pm['capped'] * 100:>3.0f}%")
        if d["judge"]:
            line += f" {row['judge'] if row['judge'] is not None else float('nan'):>5.2f}"
        if nc:
            if row.get("ctrl"):
                f2 = lambda x, fmt: "—" if x is None else format(x, fmt)  # noqa: E731
                line += (f" │ {f2(row['ctrl_novelty_p95'], '.2f'):>10} {f2(row['novelty_null_pct'], '.2f'):>5} "
                         f"{f2(row['ctrl_capability_drop_p50'], '.1f'):>10} {f2(row['ctrl_ppl_worse_p50'], '+.1f'):>9}%")
            else:
                line += f" │ {'':>10} {'':>5} {'':>10} {'':>10}"
        if rcd:
            x = row.get("reactivity") or {}
            line += f" │ {x.get('with', 0):>5.2f} {x.get('without', 0):>5.2f} {x.get('reactivity', 0):>+6.2f}"
            if rcd["head_controls"]:
                cx = x.get("ctrl")
                line += (f" {cx['p95']:>+7.2f} {x['null_pct'] * 100:>4.0f}%" if cx and cx.get("p95") is not None
                         else f" {'':>7} {'':>5}")
        if dmx:
            line += (f" │ {_f(row.get('dir_drop_a'), '+7.2f')} {_f(row.get('drift_orth_a'), '7.4f')} {_f(row.get('drift_orth_b'), '7.4f')}"
                     + (f" {_f(row.get('rate'), '6.2f')}" if dmx.get("behavior") else ""))
            if nc:
                npct = row.get("rate_null_pct") if row.get("rate_null_pct") is not None else row.get("dir_null_pct")
                line += f" {_f(None if npct is None else npct * 100, '4.0f')}%"
        if inkd:
            bk = row.get("broken") or {}
            line += (f" │ {bk.get('empty', 0):>3} {bk.get('no_answer', 0):>5} {bk.get('loop', 0):>5} {bk.get('cut_answer', 0):>5} "
                     f"{bk.get('reasoning_median', 0):>5.0f} {_f(row.get('reply_logprob_drop'), '+9.4f')}")
        if ksel:
            kr = row.get("keyed") or {}
            line += f" │ {_f(kr.get('selectivity'), '+.3g'):>7}"
            if knull:
                kn = kr.get("null_pct")
                line += f" {kn * 100:>4.0f}%" if kn is not None else f" {'—':>5}"
        lines.append(line + ("  可发布" if row["shippable"] else "  " + "、".join(k for k, ok in row["ok"].items() if not ok) + " ×"))
    ok = [r_["dose"] for r_ in d["rows"] if r_["shippable"] and r_["dose"] > 0]
    verdict = (f"可发布的最大倍率：{max(ok):g}" if ok else "没有可发布的倍率（0 除外）")
    text = (f"eval {d['name']}（when={d['when']}、{d['suite']['n_tasks']} 个任务、{d['seconds']:.0f} 秒"
            + ("、不带思考" if (d.get("thinking") or {}).get("on") is False else "") + f"）→ {d['path']}\n"
            + "\n".join(lines) + f"\n标准：能力下降不超过 {th['capability_drop_pt']:g}pt、ppl 上升不超过 {th['ppl_worse_pct']:g}%、混入不增加。"
            + verdict)
    if nc:
        text += (f"\n对照：每个倍率使用 {nc} 个同等大小的随机方向配方。如果新词超过对照 p95（null ≥ 0.95），"
                 "且能力、ppl 的恶化与对照相当，则恶化来自幅度而非方向")
    elif random_controls:
        text += "\n无法创建对照（仅含 gain 的配方没有方向）"
    if rcd:
        text += (f"\n反应性（{rcd['name']}、{rcd['n_pairs']} 对、{rcd['max_tokens']} 个 token）：有/无触发词时判定的一致率及其差。"
                 + (f"对照为相同 k 的随机注意力头 {rcd['head_controls']} 个" if rcd["head_controls"] else "")
                 + ("" if rcd["head_controls"] or not head_controls else "配方不含注意力头，因此无法创建注意力头对照"))
    if dmx:
        text += (f"\n方向 {dmx['direction']}（L{dmx['layers'][-1]}）：下降 = A 侧投影值下降幅度，A正交 / B正交 = 残差差的正交分量 ÷ 残差" + ("，一致率 = A 侧判定（validate.match）" if dmx.get("behavior") else ""))
        if inkd and inkd.get("kind") != "think":
            text += "（Inkling 2：不读取残差，而是读取第 6～17 层最后一段的 MLP 输入和最后混合的输出。点 48 = 最后混合的输出）"
    if inkd:
        it = inkd["items"]
        thk = inkd.get("thinking") or {}
        text += (("\n带思考" + (f"(reasoning_effort {thk['effort']})" if thk.get("effort") else "") if inkd.get("kind") == "think"
                  else "\nInkling 2") + f"\nInkling 2：读取回复的指标（能力、混入、新词、judge、反应性、一致率）是在思考之后的回答上测量的（思考上限 "
                 f"{inkd['reasoning_tokens']} token，问题 exact {it['exact']}、format {it['format']}、mix {it['mix']}、persona {it['persona']}。"
                 "各倍率都会写自己的思考）。ppl 是直接读取参考文本的值。空 = 回答为空，思考截断 = 思考途中达到上限，"
                 "循环 = 重复，回答截断 = 回答达到上限被截断，思考 = 思考长度的中位数，回复lp下降 = 让模型读取无干预回复（思考和回答）时"
                 "平均对数概率的下降幅度（越大表示回复越容易改变。回答几乎由之前的思考决定，因此效果会体现在思考上）。"
                 "未测量下一 token 的 KL")
        ex = inkd.get("expected") or {}
        if ex:
            text += f"（预计约 {ex['seconds'] / 60:.0f} 分钟" + ("，无干预回复使用了之前的结果" if ex.get("base_cached") else "") + "）"
    if kd and "skipped" in kd:
        text += f"\n未测量 keyed 的 eval 选择性: {kd['skipped']}" + (f"\n提示: {kd['hint']}" if kd.get("hint") else "")
    elif kd:
        text += "\n" + "\n".join(kd.get("text") or [])
    if ksel:
        kL = next(row["keyed"].get("layer") for row in d["rows"] if row.get("keyed"))
        text += (f"\n行的选择性 = L{kL} 的 eval 选择性(残差在 r̂ 方向上的变化，写入位置 − 不希望写入位置。按写入方向对齐的值，应用整个配方后的结果。与 key-check 的选择性是不同的量)"
                 + ("。null = 比替换为比较用键的对照中多少比例更大" if knull else ""))
    for n_ in d.get("notes") or []:
        if kd and n_.startswith("keyed: "):              # keyed の注は上の keyed の表示に入っている
            continue
        text += f"\n注意: {n_}"
    top = d["rows"][-1]["persona"]["top_words"][:8]
    if top:
        text += f"\n倍率 {d['rows'][-1]['dose']:g} 下在多个提示词中新出现的词：" + ", ".join(f"{w}({n})" for w, n in top)
    return d, text, 0


@gne_command(app, "ablate")
def ablate(c: Common, holder: dict,
           direction: str = typer.Option(..., "--direction", help="用 gne direction 创建的方向名称（也可用反向查找方向）"),
           from_layer: Optional[int] = typer.Option(None, "--from-layer", help="使用在哪一层测得的 r（默认使用 --select 选中的层）"),
           per_layer: bool = typer.Option(False, "--per-layer", help="逐层消除该层测得的 r_L"),
           layers: str = typer.Option("all", "--layers", help="消除层：all / 10-40 / 1,5,9-12"),
           scale: float = typer.Option(1.0, "--scale", help="消除比例（1 为全部，0.5 为一半）"),
           out: Optional[Path] = typer.Option(None, "--out", "-o", help="输出（默认 <root>/export/<方向>-ablate.lora.gguf；--bake 时为 -ablate.gguf）"),
           bake: bool = typer.Option(False, "--bake", help="不生成 LoRA，而生成改写权重的 GGUF"),
           in_path: Optional[Path] = typer.Option(None, "--in", help="--bake 的原始 GGUF（默认 --model）"),
           requant: str = typer.Option("q8_0", "--requant", help="--bake 改写后张量的类型：q8_0 / f16"),
           via_f16: bool = typer.Option(False, "--via-f16", help="--bake：先写为 F16，再用 llama-quantize 恢复原类型"),
           imatrix: Optional[Path] = typer.Option(None, "--imatrix", help="--via-f16：IQ1～IQ2 系模型所需的 imatrix"),
           llama_quantize: Optional[str] = typer.Option(None, "--llama-quantize", help="--via-f16 使用的 llama-quantize 路径"),
           skip_embed: bool = typer.Option(False, "--skip-embed", help="不投影嵌入（token_embd）"),
           verify: bool = typer.Option(False, "--verify", help="检查导出结果的 V13（r 分量）；bake 时还检查 V14（LoRA 与 greedy 一致性）")):
    """将方向 r 的投影消除（abliteration）导出为 LoRA 适配器 GGUF 或改写权重的 GGUF（§6.17）。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in 与 --model 指向不同文件")
    if via_f16 and not bake:
        raise GneError("BAD_ARGS", "--via-f16 需与 --bake 一起使用")
    s = holder["session"] = c.session(in_path)
    out = out or s.store.export_dir() / (f"{direction}-ablate.gguf" if bake else f"{direction}-ablate.lora.gguf")
    d = s.ablate(direction, out, from_layer=from_layer, per_layer=per_layer, layers=parse_layers(layers), scale=scale,
                 embed=not skip_embed, bake=bake, requant=requant, via_f16=via_f16,
                 imatrix=str(imatrix) if imatrix else None, llama_quantize=llama_quantize, verify=verify)
    src = "各层 r_L" if d.get("per_layer") else f"在 L{d['from_layer']} 测得的 r"
    Ls = d["layers"]
    head = (f"{d['path']}（{d['bytes'] / 2**20:.1f} MiB、{'LoRA' if d['kind'] == 'lora' else 'bake ' + d['requant']}、"
            f"{src}、层 {Ls[0]}～{Ls[-1]}（{len(Ls)} 层）、scale {d['scale']:g}、嵌入 {'有' if d['embed'] else '无'}、"
            f"{d['seconds']:.0f} 秒）")
    lines = [head]
    if d["kind"] == "lora":
        lines.append(f"用法：llama-cli -m <model> --lora {d['path']}（用 --lora-scaled {d['path']} 0.5 只消除一半）")
    ok = True
    v = d["verify"]
    if v and "v13" in v:
        t = v["v13"]
        lines.append(f"V13：|r·l_out − 期望值| / ‖l_out‖ 最大 {t['max_dev']:.2e}"
                     + (f"（{'通过' if t['pass'] else '未通过'}）" if t["pass"] is not None else f"（{t['note']}）"))
        ok &= t["pass"] is not False
    if v and "v14" in v:
        t = v["v14"]
        lines.append(f"V14：LoRA 与 bake 的 greedy {t['n_tokens']} 个 token：" + "、".join(t["summary"])
                     + f"（{'通过' if t['pass'] else '未通过'}）" + (f"（{t['note']}）" if t["note"] else ""))
        ok &= t["pass"]
    return d, "\n".join(lines), 0 if ok else 1


# --- lens / reverse(Phase 2) -----------------------------------------------------------------------------

_NEURONS = typer.Option("all", "--neurons", help="all / random:384 / 1,5,9-12")
_SHOW = typer.Option(20, "--show", help="显示的神经元数量（all / random 时从高到低）")


def _toks(ts: list[str], n: int = 8) -> str:
    return " ".join(repr(t) for t in ts[:n])


@gne_command(lens_app, "logit", "lens logit")
def lens_logit(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"), neurons: str = _NEURONS,
               top_k: int = typer.Option(12, "--top-k"), show: int = _SHOW):
    """对整层（或指定）神经元执行 logit lens（仅权重，无推理）。"""
    s = holder["session"] = c.session()
    d = s.lens_logit(layer, neurons=neurons, top_k=top_k, show=show)
    lines = [f"{d['path']}（{d['n_neurons']} 个神经元、{d['seconds']:.1f} 秒）"]
    for r in d["neurons"]:
        lines.append(f"  N{r['neuron']:<6} peak z {r['peak_z']:5.1f}  ↑ {_toks(r['up'])}\n{'':16}↓ {_toks(r['down'])}")
    return d, "\n".join(lines), 0


@gne_command(lens_app, "steer", "lens steer")
def lens_steer(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"), neurons: str = _NEURONS,
               dose: float = typer.Option(0.8, "--dose", help="rel dose"),
               random_controls: int = typer.Option(64, "--random-controls"),
               top_k: int = typer.Option(12, "--top-k"), show: int = _SHOW,
               resume: bool = typer.Option(True, "--resume/--no-resume", help="从已保存的结果继续"),
               direction: Optional[str] = typer.Option(None, "--direction", help="--budget：按写入方向与该方向的接近程度排序选择（默认使用最后创建的方向）"),
               yes: bool = _YES, budget: Optional[str] = _BUDGET, workers: Optional[str] = _WORKERS):
    """对整层（或指定）神经元执行 steer lens（±dose 操控时下一 token 的变化，含随机对照）。"""
    s = holder["session"] = c.session()
    g = _gate(s, "lens_steer", {"layer": layer, "neurons": neurons, "random_controls": random_controls,
                                **({"direction": direction} if direction else {})}, yes, budget)
    if workers:
        d = _via_workers(s, "lens_steer", {"layer": layer, "neurons": g["neurons"], "dose": dose,
                                           "random_controls": random_controls, "top_k": top_k, "resume": resume,
                                           "show": show}, workers)
        text = d.pop("text")
        return d, text, 0
    d = s.lens_steer(layer, neurons=g["neurons"], dose=dose, random_controls=random_controls, top_k=top_k,
                     resume=resume, show=show)
    nl = d["null"]
    lines = [f"{d['path']}（已完成 {d['n_done']}/{s.meta.n_ff_at(layer)}、对照 {d['n_controls']}、{d['seconds']:.1f} 秒）",
             f"对照 KL(+)：中位数 {nl['pos']['p50'] or 0:.3f} / 95% {nl['pos']['p95'] or 0:.3f} / 最大 {nl['pos']['max'] or 0:.3f}"]
    for r in d["neurons"]:
        lines.append(f"  N{r['neuron']:<6} KL+ {r['kl_pos']:.3f}({r['pct_pos']:.0%})  KL- {r['kl_neg']:.3f}({r['pct_neg']:.0%})"
                     f"\n{'':10}+ {_toks(r['up'])}\n{'':10}- {_toks(r['down'])}")
    return d, "\n".join(lines), 0


@gne_command(app, "reverse")
def reverse(c: Common, holder: dict,
            contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照提示词集 YAML（configs/contrast/）"),
            directions: Optional[str] = typer.Option(None, "--directions", help="已保存的方向（名称或路径，也可用 import-cvec 的结果）"),
            method: str = typer.Option("mean_diff", "--method", help="mean_diff / pca1"),
            positions: str = typer.Option("all", "--positions", help="all / last / assistant"),
            top: int = typer.Option(200, "--top", help="候选数量"),
            layers: str = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12"),
            verify: bool = typer.Option(False, "--verify", help="对高位候选运行 quick 设计的 rollout（含对照）"),
            verify_top: Optional[int] = typer.Option(None, "--verify-top", help="--verify 运行的候选数量（默认 --top）"),
            verify_controls: int = typer.Option(8, "--verify-controls", help="--verify 每层的随机对照数量"),
            max_tokens: int = typer.Option(128, "--max-tokens"),
            name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用对照提示词集的 name）"),
            standardize: bool = typer.Option(True, "--standardize/--no-standardize",
                                             help="在按残差各维方差归一化的空间中计算 cos（F17）"),
            show: int = typer.Option(20, "--show"),
            yes: bool = _YES, budget: Optional[str] = _BUDGET):
    """创建对照方向，并按 cos 对全部层、全部神经元排序（反向查找）。"""
    if method not in ("mean_diff", "pca1") or positions not in ("all", "last", "assistant"):
        raise GneError("BAD_ARGS", "--method 为 mean_diff / pca1，--positions 为 all / last / assistant")
    s = holder["session"] = c.session()
    vb = None
    if verify:
        g = _gate(s, "reverse", {"verify": True, "top": top, "verify_top": verify_top, "verify_controls": verify_controls,
                                 "max_tokens": max_tokens}, yes, budget)
        vb = g.get("verify_budget_s")
    d = s.reverse(contrast=contrast, directions=directions, method=method, positions=positions, top=top,
                  layers=parse_layers(layers), verify=verify, verify_top=verify_top, verify_controls=verify_controls,
                  max_tokens=max_tokens, name=name, standardize=standardize, verify_budget_s=vb)
    lines = [f"{d['candidates_path']}（{d['n_candidates']} 个候选、{d['seconds']:.1f} 秒）",
             "各层 |cos| 前 1% 的平均：" + " ".join(f"L{r['layer']}:{r['top1pct_abs_cos']:.3f}" for r in d["layers"])]
    for i, cd in enumerate(d["candidates"][:show]):
        extra = "".join(f"  {k} {cd[k]:+.3g}" for k in ("act_diff", "steer_kl") if cd[k] is not None)
        who = f"E{cd['expert']} N{cd['expert_neuron']}" if cd.get("expert") is not None else f"N{cd['neuron']}"
        lines.append(f"  {i + 1:>3}. L{cd['layer']} {who}  cos {cd['cos']:+.3f}（推动方向 {'+' if cd['sign'] > 0 else '-'}）{extra}")
    if d["verify"]:
        lines.append(f"rollout({d['verify']['design']}): " + ", ".join(r["path"] for r in d["verify"]["runs"]))
        for ex in d["verify"]["examples"][:min(show, 10)]:
            lines.append(f"  L{ex['layer']} N{ex['neuron']} ({'+' if ex['sign'] > 0 else '-'}) {ex['prompt']}: "
                         f"{ex['text'][:160]!r}")
    return d, "\n".join(lines), 0


@gne_callback(direction_app, "direction")
def direction(c: Common, holder: dict,
              contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集 YAML（与 reverse 相同格式；选层使用 validate.match）"),
              name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用对照集的 name）"),
              positions: str = typer.Option("last", "--positions", help="last（生成提示词的最后一个 token）/ all / assistant / response（用 A、B 的 system 生成回复，并用回复 token 测量）"),
              response_tokens: int = typer.Option(96, "--response-tokens", help="--positions response 时生成的回复长度"),
              select: Optional[str] = typer.Option(None, "--select", help="auto（逐候选层测量效果后选择）或层号"),
              layer: Optional[int] = typer.Option(None, "--layer", help="手动指定层（等同于 --select <编号>）"),
              mode: str = typer.Option("ablate", "--mode", help="--select auto 的测量方式：ablate（消除后效果是否下降）/ add（加入后效果是否上升）"),
              layers: Optional[str] = typer.Option(None, "--layers", help="候选层（默认 0.3～0.8·n_layer。10-24、10-24:2、12,16）"),
              dose: float = typer.Option(1.0, "--dose", help="mode=add 时加入的幅度（平均差 mean_A − mean_B 的倍数）"),
              max_tokens: int = typer.Option(64, "--max-tokens"),
              kl_max: float = typer.Option(0.1, "--kl-max", help="mode=ablate：B 侧下一 token KL 的上限"),
              min_distinct: float = typer.Option(0.8, "--min-distinct", help="mode=add：distinct-4 的下限（检查是否重复）"),
              per_layer: bool = typer.Option(False, "--per-layer", help="mode=ablate：同时测量将各层 r_L 应用于对应层的变体"),
              judge_model: Optional[Path] = typer.Option(None, "--judge-model", help="用于判定的另一个 GGUF（替代 validate.match）"),
              judge_target: Optional[str] = typer.Option(None, "--judge-target", help="传给 judge 的目的人格（默认 validate.target 或 system_a）"),
              random_controls: int = typer.Option(16, "--random-controls", help="--select auto：每层同等大小的随机方向对照数量（0 为无对照）"),
              same_reply: bool = typer.Option(False, "--same-reply", help="--positions response：B 侧也读取 A 侧的回复（让两种条件读取同一回复所得之差，不包含读取文字不同带来的成分）。默认仍与以往相同，读取各自条件自己的回复"),
              segments: Optional[str] = typer.Option(None, "--segments", help="--positions response：同时按回复位置分段创建方向（例如 0,1-3,4-。位置 0 = 开始写回复之前）。第 i 段的方向可用 NAME.seg<i> 这个名称"),
              stack_layers: Optional[str] = typer.Option(None, "--stack-layers", help="与 --same-reply 和 --segments 一起使用：将带分段的方向设为写入这些层（例如 11-23 或 11,18,23，也可混写为 11,14-16）的前提值（上层使用写入下层后的剩余部分）。因为要逐层重读回复，所以耗时较长（与层数 − 1 成正比，会计入估算）"),
              stack_fast: bool = typer.Option(False, "--stack-fast", help="与 --stack-layers 一起使用：逐层重读时，对连续分段的范围一次读取（更快。在 27B IQ2_XS 上约快 11 倍）。上层方向与默认读取略有不同（cos 不低于 0.9996），用其创建的 LoRA 回复也不会完全相同。默认读取只在结果不变的范围合并读取"),
              yes: bool = _YES):
    """从对照集创建并保存全层方向 r_L（mean_A − mean_B），再用 --select auto 选择效果较大的层（§6.17）。
    创建的方向可用 L:dir:NAME:dose 单元加入（gne steer / chat / eval / export-cvec）。
    gne direction score 无需生成，测量方向的分辨度（每层的 cohen_d）和干预效果（CHANGE-06 B）。
    gne direction key / key-check / keys / key-verify / key-experts 创建并验证键控写入（keyed、CHANGE-07）的键（key-experts 用于选择 MoE expert:e 键的专家）。
    key-from-behave 从应用 CHiPS 配方后行为仍然出现的问题（gne behave 的结果）创建 keyed 对照集 JSON。
    key-causal / key-causal-verify 分两步寻找 keyed 有效的场所（层、写入目标、α）：先不生成文本做筛选，再用生成结果验证。"""
    if contrast is None:
        raise GneError("BAD_ARGS", "--contrast 是必需的", "创建方向：gne direction --contrast <对照集>；"
                                                          "测量：gne direction score --name <方向> --contrast <对照集>")
    if mode not in ("ablate", "add"):
        raise GneError("BAD_ARGS", "--mode 必须是 ablate 或 add")
    if layer is not None:
        if select not in (None, str(layer)):
            raise GneError("BAD_ARGS", "--layer 与 --select 只能指定一个")
        select = str(layer)
    s = holder["session"] = c.session()
    _gate(s, "direction", {"contrast": str(contrast), "positions": positions, "select": select, "mode": mode,
                           "layers": layers, "max_tokens": max_tokens, "response_tokens": response_tokens,
                           "random_controls": random_controls, "same_reply": same_reply, "segments": segments,
                           "stack_layers": stack_layers, "stack_fast": stack_fast}, yes, None)
    d = s.direction(contrast=contrast, name=name, positions=positions, select=select, mode=mode, layers=layers,
                    dose=dose, max_tokens=max_tokens, kl_max=kl_max, min_distinct=min_distinct, per_layer=per_layer,
                    judge_model=judge_model, judge_target=judge_target, response_tokens=response_tokens,
                    random_controls=random_controls, same_reply=same_reply, segments=segments, stack_layers=stack_layers,
                    stack_fast=stack_fast)
    lines = [f"{d['path']}（A/B 各 {d['n_prompts']} 个会话、行数 {d['n_rows']}、位置 {d['positions']}、{d['seconds']:.0f} 秒）",
             "创建方式：" + ("让 A 侧、B 侧两种条件都读取同一回复（A 侧的回复）所得之差（--same-reply）" if d.get("same_reply")
                         else "读取各自条件自己的文字所得之差（以往的创建方式）"),
             *([("带分段的方向：" + "、".join(f"{x['name']}（位置 {x['positions']}）" for x in d["segments"])
                 + (f"。层 {','.join(map(str, d['stack_layers']))} 是补上下面各层后的剩余" if d.get("stack_layers") else "")
                 + ("（快速读取 --stack-fast。与使用默认读取创建的方向略有不同。适合探索）" if d.get("stack_fast")
                    else ("（默认读取）" if len(d.get("stack_layers") or []) > 1 else "")))]
               if d.get("segments") else []),
             "各层 ‖平均差‖/ρ（换算为 rel dose 的幅度）及与上一层的 cos："]
    lines.append("  " + " ".join(f"L{r['layer']}:{r['rel']:.2f}" if r["rel"] is not None else f"L{r['layer']}:—"
                                 for r in d["layers"]))
    lines.append("  " + " ".join(f"L{r['layer']}:{r['cos_prev']:+.2f}" for r in d["layers"] if r["cos_prev"] is not None))
    sel = d["select"]
    if sel and sel["mode"] == "manual":
        lines.append(f"已选择层 {sel['selected']}（手动指定）")
    elif sel:
        key = sel["metric"]
        b = sel["base"]
        head = (f"选层（mode={sel['mode']}、{sel['n_prompts']} 个提示词、{sel['max_tokens']} 个 token"
                + (f"、dose {sel['dose']:g}" if sel["dose"] is not None else "") + f"、{sel['seconds']:.0f} 秒）")
        lines += [head, f"  无干预：{key} {b[key]:.2f}  distinct-4 {b['distinct4']:.2f}",
                  f"  {'层':>4} {'效果':>6} {key:>6} {'KL':>7} {'d4':>5}" + (f" {'rel':>5}" if sel["mode"] == "add" else "")
                  + (f" {'对照p95':>7} {'null':>5}" if sel.get("random_controls") else "")]
        for r in sel["rows"] + ([{**sel["per_layer"], "layer": "逐层"}] if sel["per_layer"] else []):
            mark = "  ← 选择" if r["layer"] == sel["selected"] else ("" if r["ok"] else "  ×")
            eff = "—" if r["effect"] is None else f"{r['effect']:+.2f}"
            val = "—" if r.get(key) is None else f"{r[key]:.2f}"
            rel = f" {r['rel_dose']:>5.2f}" if r.get("rel_dose") is not None else ""
            ctl = ""
            if sel.get("random_controls") and r.get("ctrl_effect_p95") is not None:
                ctl = f" {r['ctrl_effect_p95']:>+7.2f} {r['null_pct'] * 100:>4.0f}%"
            elif sel.get("random_controls"):
                ctl = f" {'—':>7} {'—':>5}"
            lines.append(f"  {r['layer']!s:>4} {eff:>6} {val:>6} {r['kl']:>7.3f} {r['distinct4']:>5.2f}{rel}{ctl}{mark}")
        crit = sel["criteria"]
        lines.append("标准：" + (f"KL ≤ {crit['kl_max']:g}" if "kl_max" in crit else f"distinct-4 ≥ {crit['min_distinct']:g}")
                     + (f"、效果 > 对照（同等大小的随机方向 {sel['random_controls']} 条）的 p95"
                        + ("。不满足标准的层、效果不高于 0 的层（—）未运行对照" if sel["mode"] == "add" else "")
                        if sel.get("random_controls") else "")
                     + ("。没有可选择的层" if sel["selected"] is None else ""))
        if sel["selected"] is not None and sel["mode"] == "add":
            rd = next(r["rel_dose"] for r in sel["rows"] if r["layer"] == sel["selected"])
            lines.append(f"试一试（平均差的 {sel['dose']:g} 倍 = rel {rd:.2f}）："
                         f"gne steer --unit {sel['selected']}:dir:{d['name']}:+{rd:.2f} -p \"Who are you?\" --compare")
    return d, "\n".join(lines), 0


# --- sweep / rank(Phase 3) --------------------------------------------------------------------------------

@gne_command(app, "sweep")
def sweep(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"),
          neurons: str = typer.Option("random:384", "--neurons", help="all / random:384 / 1,5,9-12（可用逗号混合）"),
          design: str = typer.Option("main_rel", "--design", help="configs/designs.yaml 中的名称（main_rel / quick / calib）"),
          random_controls: int = typer.Option(64, "--random-controls"),
          max_tokens: int = typer.Option(128, "--max-tokens"),
          top_k: int = typer.Option(5, "--top-k", help="每步记录的候选数量"),
          run: Optional[str] = typer.Option(None, "--run", help="run 名称（默认 L<层>-<设计>）"),
          prompt_set: str = typer.Option("en", "--prompt-set", help="configs/prompts/default.yaml 的组（en / ja）"),
          dose_unit: str = typer.Option("rel", "--dose-unit"),
          resume: bool = typer.Option(True, "--resume/--no-resume", help="从输出 JSONL 的后续位置继续"),
          yes: bool = _YES, budget: Optional[str] = _BUDGET, workers: Optional[str] = _WORKERS):
    """操控神经元（及随机对照）生成文本，并将 rollout 写入 JSONL（穷举）。"""
    s = holder["session"] = c.session()
    g = _gate(s, "sweep", {"layer": layer, "neurons": neurons, "design": design, "random_controls": random_controls,
                           "max_tokens": max_tokens, "prompt_set": prompt_set}, yes, budget)
    if workers:
        name = run or f"L{layer}-{g['design']}"
        d = _via_workers(s, "sweep", {"layer": layer, "neurons": g["neurons"], "design": g["design"],
                                      "random_controls": g["random_controls"], "max_tokens": max_tokens, "top_k": top_k,
                                      "run": name, "prompt_set": prompt_set, "dose_unit": dose_unit, "resume": resume},
                         workers)
        text = d.pop("text")
        return d, text + f"\n下一步：gne rank --run {name}（合并读取各工作进程的 part-*）", 0
    d = s.sweep(layer, neurons=g["neurons"], design=g["design"], random_controls=g["random_controls"], max_tokens=max_tokens,
                top_k=top_k, run=run, prompt_set=prompt_set, dose_unit=dose_unit, resume=resume)
    text = (f"{d['path']}（{d['n_neurons']} 个神经元 + 对照 {d['n_controls']}、{d['design']}、"
            f"新增 rollout {d['n_new_records']}、{d['seconds']:.0f} 秒）\n下一步：gne rank --run {d['run']}")
    return d, text, 0


@gne_command(app, "rank")
def rank(c: Common, holder: dict, run: str = typer.Option(..., "--run", help="run 名称或 JSONL 路径"),
         show: int = typer.Option(40, "--show"),
         find: Optional[list[int]] = typer.Option(None, "--find", help="输出该神经元的排名（可重复）"),
         word_unit: str = typer.Option("tokens", "--word-unit", help="tokens（按 token id，默认）/ regex"),
         max_rel: float = typer.Option(1.6, "--max-rel", help="统计词时使用的 rollout rel_push 上限")):
    """从 sweep 的 rollout 创建 units.jsonl，按词汇聚集量（mass）排序并显示前列。"""
    s = holder["session"] = c.session()
    d = s.rank(run, word_unit=word_unit, max_rel=max_rel, show=show, find=find)
    cm = d["control_mass"]
    lines = [f"{d['units_path']}（{d['n_neurons']} 个神经元 + 对照 {d['n_controls']}、词单位 {word_unit}）",
             f"对照 mass：中位数 {cm['p50'] or 0:.2f} / 95% {cm['p95'] or 0:.2f} / 最大 {cm['max'] or 0:.2f}、"
             f"高于全部对照的神经元 {d['n_above_all_controls']}"]

    def row(u):
        who = f"N{u['neuron']}" if u["kind"] == "neuron" else f"random{u['neuron']}"
        rk = f"#{u['rank']:<4}" if u["rank"] else "     "
        null = f"{u['null_pct']:.0%}" if u["null_pct"] is not None else "-"
        ws = ", ".join(f"{w}({cnt})" for w, cnt, _ in u["words"][:6])
        return f"  {rk} {who:<11} mass {u['mass']:6.2f}  null {null:>4}  {ws}"

    lines += [row(u) for u in d["units"]]
    for u in d["find"]:
        lines.append("--find:" + row(u))
    return d, "\n".join(lines), 0


# --- chat / neuron / mcp(Phase 4) -------------------------------------------------------------------------

@gne_command(app, "chat")
def chat(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
         dose_unit: Optional[str] = _DOSE_UNIT,
         dose: Optional[float] = typer.Option(None, "--dose", help="统一各单元的 dose 幅度（保留符号）"),
         left: Optional[Path] = typer.Option(None, "--left", help="左列配方（默认为 −配方）"),
         right: Optional[Path] = typer.Option(None, "--right", help="右列配方（默认为 +配方）"),
         center: Optional[Path] = typer.Option(None, "--center", help="中列配方（默认为无干预）"),
         prompt: Optional[list[str]] = typer.Option(None, "--prompt", "-p",
                                                    help="用户输入（多个可组成多轮）。未指定时进入交互模式"),
         system: Optional[str] = typer.Option(None, "--system"),
         max_tokens: int = typer.Option(256, "--max-tokens"),
         stream: bool = typer.Option(True, "--stream/--no-stream", help="边生成边显示"),
         when: Optional[str] = _WHEN, ablate: Optional[str] = _ABLATE,
         temperature: Optional[float] = _TEMP, top_k: Optional[int] = _TOP_K, top_p: Optional[float] = _TOP_P,
         min_p: Optional[float] = _MIN_P, presence_penalty: Optional[float] = _PRES,
         sample_seed: Optional[int] = _SSEED, greedy: bool = _GREEDY, lora_when: str = _LORA_WHEN,
         reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort",
                                                        help="传给聊天模板的思考量（reasoning_effort。Inkling 2 为 none / minimal / "
                                                             "low / medium / high / xhigh / max 或 0～0.99。省略则使用模板默认值）"),
         hide_reasoning: bool = typer.Option(False, "--hide-reasoning",
                                             help="对于在回答前写思考的模型（Inkling 2、带思考的 <think> 形式），不输出思考，只输出长度和回答"
                                                  "（默认用 <think> … </think> 包围并输出思考）"),
         thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking",
                                                 help="带思考 / 不带思考对话（<think> 形式的模型。省略则使用模型默认：聊天模板"
                                                      "默认思考的形式（Qwen3.x、Bonsai 2.5）为带思考）。历史中只放入回答")):
    """−/0/+ 三列对比聊天（共享用户输入，逐列回复）。采样时三列使用相同 seed。"""
    from .chat import ChatState, chat_turn, effort_value, make_columns
    from .think import template_thinks
    s = holder["session"] = c.session()
    if s.weights.inkling is None and template_thinks(s.engine.chat_template):   # <think> の形のモデル: 既定はモデルの既定
        on, eff = s.think_mode(thinking, reasoning_effort)
        s.engine.think_default, s.engine.think_ctx = on, (on, eff)
        if on and eff is not None:
            s.engine.template_vars = {**s.engine.template_vars, "reasoning_effort": eff}
    else:
        if thinking:
            raise GneError("BAD_ARGS", "该模型的聊天模板没有思考开关（<think>）")
        eff = effort_value(s.engine.chat_template, reasoning_effort)
        if eff is not None:
            s.engine.template_vars = {**s.engine.template_vars, "reasoning_effort": eff}
    if when:
        from .when import parse_when
        parse_when(when)
    base = s.recipe(units=unit, path=recipe, dose_unit=dose_unit, ablate=ablate) if (unit or recipe or ablate) else None
    sp = _sampling(base, greedy, temperature, top_k, top_p, min_p, presence_penalty, sample_seed)
    load = lambda p: s.recipe(path=p) if p else None  # noqa: E731
    if s.weights.inkling is not None and base is None and not (left or right or center):
        # Inkling 2(docs/inkling2.md): レシピを指定しないときは、無介入の 1 列だけで話す
        from .chat import Column
        cols = [Column("0（无干预）", None)]
    else:
        cols = make_columns(base, dose=dose, left=load(left), right=load(right), center=load(center))
    live = stream and not c.json

    def on_column(i, col):
        print(f"\n── [{i + 1}] {col.label} ──", file=sys.stderr if c.json else sys.stdout, flush=True)

    def on_text(_i, piece):
        print(piece, end="", flush=True)

    if prompt:
        state = ChatState(cols, system)
        turns = []
        for user in prompt:
            if live:
                print(f"\n> {user}", flush=True)
            turns.append({"user": user, "replies": chat_turn(s, state, user, max_tokens=max_tokens,
                                                             on_text=on_text if live else None,
                                                             on_column=on_column if live else None,
                                                             when_override=when, sampling=sp, lora_when=lora_when,
                                                             hide_reasoning=hide_reasoning)})
        d = {"columns": [{"label": col.label, "recipe": col.recipe.to_dict() if col.recipe else None} for col in cols],
             "system": system, "turns": turns, "sampling": None if sp is None else sp.to_dict()}
        if live:
            print()
            return d, "", 0
        lines = []
        for t in d["turns"]:
            lines.append(f"> {t['user']}")
            for col, rep in zip(d["columns"], t["replies"], strict=True):
                rtx = f"、思考 {rep['reasoning_tokens']} tok" if hide_reasoning and rep.get("reasoning_tokens") is not None else ""
                lines.append(f"── {col['label']} ──({rep['finish']}, {rep['n_gen']} tok{rtx})\n{rep['text']}")
        return d, "\n".join(lines), 0
    if c.json:
        raise GneError("BAD_ARGS", "使用 --json 时请通过 --prompt 传入输入（不能使用交互模式）")
    state = ChatState(cols, system)
    print("列：" + " | ".join(col.label for col in cols) + f"（{_sampling_text(sp)}）"
          + "\n用 /reset 重新开始会话，用 /quit 或 Ctrl-D 退出", file=sys.stderr)
    turns = []
    while True:
        try:
            user = input("\n> ")
        except EOFError:
            break
        if user.strip() in ("/quit", "/exit"):
            break
        if user.strip() == "/reset":
            state.reset()
            continue
        if not user.strip():
            continue
        replies = chat_turn(s, state, user, max_tokens=max_tokens, on_text=on_text if stream else None,
                            on_column=on_column if stream else None, when_override=when, sampling=sp,
                            lora_when=lora_when, hide_reasoning=hide_reasoning)
        if not stream:
            for col, rep in zip(cols, replies, strict=True):
                rtx = f"（思考 {rep['reasoning_tokens']} 个 token）\n" if hide_reasoning and rep.get("reasoning_tokens") is not None else ""
                print(f"── {col.label} ──\n{rtx}{rep['text']}")
        else:
            print()
        turns.append({"user": user, "replies": replies})
    return {"columns": [{"label": col.label, "recipe": col.recipe.to_dict() if col.recipe else None} for col in cols],
            "system": system, "turns": turns}, "", 0




def _via_workers(s, kind: str, params: dict, workers: str) -> dict:
    """放入文件队列，并等待所有分片完成。"""
    from .workers import submit, wait
    sub = submit(s, kind, params, workers=workers)
    sys.stderr.write(f"已将任务拆成 {len(sub['jobs'])} 份分发给工作进程 {', '.join(sub['workers'])}（group {sub['group']}）\n")
    t0 = time.monotonic()
    js = wait(s.store.root, sub["group"], progress=s.progress)
    ok = all(j["status"] == "done" for j in js)
    lines = [f"{kind}（工作进程 {len(js)} 个、实际耗时 {time.monotonic() - t0:.0f} 秒）"]
    for j in js:
        el = (j.get("finished") or 0) - (j.get("started") or 0)
        lines.append(f"  {j['worker']}：{j['status']}、{el:.0f} 秒" + (f"、{j['error']['message']}" if j.get("error") else ""))
        if j.get("merge"):
            lines.append(f"  合并：{j['merge']['merged']}（神经元 {j['merge']['n_done']}、对照 {j['merge']['n_controls']}）")
    info = {"group": sub["group"], "workers": sub["workers"], "ok": ok, "wall_seconds": time.monotonic() - t0,
            "parts": [{"worker": j["worker"], "status": j["status"], "error": j.get("error"),
                       "seconds": (j.get("finished") or 0) - (j.get("started") or 0)} for j in js]}
    if not ok:
        raise GneError("WORKER_FAILED", "\n".join(lines))
    if kind == "sweep":                       # 部分の結果を足して、ふつうの sweep と同じ形にする
        rs = [j["result"] for j in js]
        out = {"run": params["run"], "path": str(s.run_path(params["run"])), "meta": rs[0]["meta"],
               "layer": params["layer"], "design": params["design"], "prompt_set": params["prompt_set"],
               "n_neurons": sum(r["n_neurons"] for r in rs), "n_controls": params["random_controls"],
               "n_units": sum(r["n_units"] for r in rs), "n_new_records": sum(r["n_new_records"] for r in rs),
               "seconds": info["wall_seconds"]}
    else:
        out = s.lens_summary(params["layer"], neurons=params["neurons"], show=params.get("show", 20),
                             seconds=info["wall_seconds"])
    return {**out, "workers": info, "text": "\n".join(lines)}


def _gate(s, kind: str, params: dict, yes: bool, budget: Optional[str]) -> dict:
    """CHANGE-03 C：按预算缩小范围；估算超过 30 分钟且未指定 --yes 时停止。返回实际执行的参数。"""
    from .estimate import NeedsConfirm, fmt_seconds, gate
    try:
        p, est = gate(s, kind, {**params, "yes": yes, **({"budget": budget} if budget else {})})
    except NeedsConfirm as e:
        e.error.hint = (e.error.hint or "") + f"（估算明细：{e.estimate['detail']}）"
        raise e.error from e
    if est is not None and est.get("seconds"):
        b = est.get("budget")
        first = "（逐层重读按逐个读取的情况估算。首次估算会偏长）" if (est.get("detail") or {}).get("stack_first") else ""
        sys.stderr.write(f"估算：{fmt_seconds(est['seconds'])}" + (f"（已按预算缩小：{b}）" if b else "") + first + "\n")
    return p


def _metric(x, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


@gne_command(app, "worker")
def worker(c: Common, holder: dict, name: str = typer.Option(..., "--name", help="工作进程名称（例 xtx、5060）"),
           poll: float = typer.Option(2.0, "--poll", help="轮询队列的间隔（秒）"),
           once: bool = typer.Option(False, "--once", help="队列为空时退出"),
           max_jobs: Optional[int] = typer.Option(None, "--max-jobs", help="运行该数量任务后退出")):
    """工作进程（CHANGE-03 B）：从 <root>/jobs/ 的文件队列中取出发给自己（或无指定目标）的同模型任务并执行。
    按 GPU 分别启动在独立环境、独立进程中，共享 --root（docs/setup.md）。任务通过 gne sweep / lens steer 的 --workers 提交。"""
    from .workers import run_worker
    if not re.fullmatch(r"[\w.\-]+", name):
        raise GneError("BAD_ARGS", "--name 只能包含字母、数字、_、- 和 .")
    s = holder["session"] = c.session()
    s.engine                                              # 先に読み込んで VRAM を確保する
    sys.stderr.write(f"工作进程 {name}：{s.meta.model_id}、存放位置 {s.store.root}\n")
    n = run_worker(s, name, poll=poll, once=once, max_jobs=max_jobs, log=lambda m: sys.stderr.write(m + "\n"))
    return {"name": name, "model_id": s.meta.model_id, "n_jobs": n}, f"工作进程 {name}：已运行 {n} 个任务", 0


@gne_command(app, "connections")
def connections_cmd(c: Common, holder: dict, k: int = typer.Option(24, "--k", help="每个神经元保留的上游、下游数量"),
                    window: Optional[int] = typer.Option(None, "--window", help="仅处理 |j − i| ≤ window 的层对（默认全部层对）"),
                    chunk: int = typer.Option(1024, "--chunk"), yes: bool = _YES, budget: Optional[str] = _BUDGET):
    """仅用权重计算神经元间的连线（层 i 的写入对层 j 激活值的贡献，别册 §8.4，CPU）。"""
    s = holder["session"] = c.session()
    g = _gate(s, "connections", {"window": window}, yes, budget)
    d = s.connections(k=k, window=g.get("window"), chunk=chunk)
    text = (f"{d['path']}（{d['n_pairs']} 个层对、window {d['window'] if d['window'] is not None else '无'}、"
            f"{d['seconds']:.0f} 秒" + (f"、峰值 {d['peak_rss_gb']:.1f} GB" if d.get("peak_rss_gb") else "") + "）")
    return d, text, 0


@gne_command(app, "writers")
def writers_cmd(c: Common, holder: dict,
                contrast: Path = typer.Option(..., "--contrast", help="对照集 YAML（A = 想查看的状态，B = 中立）"),
                name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用对照集的 name）"),
                ref_layer: Optional[int] = typer.Option(None, "--ref-layer", help="测量贡献所沿方向的层（默认倒数第二层）"),
                replies_a: Optional[Path] = typer.Option(None, "--replies-a", help="不生成 A 的回复，改为读取现有回复（YAML / JSON 中与提示词等长的列表，或 {提示词: 回复}）"),
                replies_b: Optional[Path] = typer.Option(None, "--replies-b"),
                max_tokens: int = typer.Option(96, "--max-tokens", help="生成的回复长度"),
                show: int = typer.Option(20, "--show"), yes: bool = _YES):
    """写入器强度：在状态 A（如病娇 system）下，各神经元实际写入残差的量（激活值差 × 写入方向），
    以及对参考层方向的直接贡献。同时给出嵌入、mixer（attention、卷积）和 MLP 分别写入了该方向的多少比例。"""
    s = holder["session"] = c.session()
    _gate(s, "writers", {"contrast": str(contrast), "max_tokens": max_tokens}, yes, None)
    d = s.writers(contrast, name=name, ref_layer=ref_layer, replies_a=replies_a, replies_b=replies_b,
                  max_tokens=max_tokens, top=max(show, 50))
    t = d["totals"]
    lines = [f"{d['path']}（回复 token：A {d['n_tokens']['A']} / B {d['n_tokens']['B']}、参考 L{d['ref_layer']}、{d['seconds']:.0f} 秒）",
             f"写入 L{d['ref_layer']} 方向（‖r‖ = {d['ref_norm']:.2f}）的比例：嵌入 {t['embed']:+.0%}、mixer {t['mixer']:+.0%}、MLP {t['mlp']:+.0%}"
             f"（其中 MLP 上位 10 个 {t['top10']:+.0%}、100 个 {t['top100']:+.0%}、1000 个 {t['top1000']:+.0%}）",
             f"  {'层':>4} {'类型':<17} {'mixer':>7} {'MLP':>7} {'‖r_L‖':>7} {'cos(r_L, r*)':>12}"]
    nr = d["ref_norm"]
    for x in d["layers"]:
        if "mixer_to_ref" not in x:
            continue
        mlp = "—" if x["mlp_to_ref"] is None else f"{x['mlp_to_ref'] / nr:+.1%}"
        lines.append(f"  {x['layer']:>4} {x['mixer']:<17} {x['mixer_to_ref'] / nr:>+7.1%} {mlp:>7} {x['r_norm']:>7.2f} {x['cos_ref']:>12.2f}")
    lines.append("向该方向写入的神经元前列（贡献 = 激活值差 × 写入方向的 r* 分量，比例为相对 ‖r*‖）：")
    for x in d["top"][:show]:
        lines.append(f"  L{x['layer']:<3} N{x['neuron']:<6} {x['share']:+.2%}  激活 A {x['act_a']:+.2f} / B {x['act_b']:+.2f}  方向 {x['align']:+.2f}")
    if d.get("mlp_check_max") is not None:
        lines.append(f"校验：公式计算的 MLP 输出与捕获输出的最大差异 {d['mlp_check_max']:.1%}")
    return d, "\n".join(lines), 0


@gne_command(app, "writers-export")
def writers_export(c: Common, holder: dict, name: str = typer.Option(..., "--name", help="gne writers 分析名称"),
                   out: str = typer.Option(..., "--out", help="导出方向名称"),
                   part: str = typer.Option("mlp", "--part", help="mlp / mixer / all（mixer + MLP）/ r（残差差本身）"),
                   top: Optional[int] = typer.Option(None, "--top", help="--part mlp：仅保留对参照方向贡献前 N 的神经元"),
                   layers: Optional[str] = typer.Option(None, "--layers", help="all / 10-16 / 1,5,9-12")):
    """将写入器分析中的写入量按层导出为方向。使用 "L:dir:<out>:1"（dose_unit raw）时，
    会把 A 状态下写入该层的量原样加到该层（可通过倍率增强）。适合只添加上位写入器，检查是否会出现性格。"""
    from .writers import export_writes
    if not re.fullmatch(r"[\w.\-]+", out):
        raise GneError("BAD_ARGS", "--out 只能包含字母、数字、_、-、.")
    s = holder["session"] = c.session()
    d = export_writes(s, name, out, part=part, top=top, layers=parse_layers(layers))
    text = (f"{d['path']}（{part}{'' if top is None else f'、前 {top} 个'}、{len(d['layers'])} 层）\n"
            + "  ‖v_L‖: " + " ".join(f"L{L}:{n:.2f}" for L, n in d["norms"].items())
            + f"\n用法（raw 倍率）：--dose-unit raw " + " ".join(f"--unit {u}" for u in d["units"][:3]) + (" …" if len(d["units"]) > 3 else ""))
    return d, text, 0


@gne_command(heads_app, "contrast", "heads contrast")
def heads_contrast(c: Common, holder: dict,
                   contrast: Path = typer.Option(..., "--contrast", help="对照集 YAML（若有 triggers，也测量 trigger_mass）"),
                   name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用对照集的 name）"),
                   direction: Optional[str] = typer.Option(None, "--direction", help="用于 dir_cos 的方向（默认为与对照集同名的方向）"),
                   system_b2: Optional[str] = typer.Option(None, "--system-b2", help="用于噪声基准值的另一中立 system（默认为长度相近的中立文本）"),
                   layers: str = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12"),
                   max_tokens: int = typer.Option(48, "--max-tokens", help="比较用回复长度（以 system_a greedy 生成）"),
                   sort: str = typer.Option("z", "--sort", help="表格排序：z / trigger_mass / pattern_shift / out_shift / dir_cos（保存时按 z 排序）"),
                   show: int = typer.Option(20, "--show")):
    """分别用带人格（system_a）和中立（system_b）运行同一会话，逐注意力头测量关注与输出差异并排序。
    基準値に取中立之间（system_b 与 system_b2）的差异。"""
    from .heads import METRICS
    if sort not in ("z", *METRICS):
        raise GneError("BAD_ARGS", f"--sort 必须是 z / {' / '.join(METRICS)} 之一")
    s = holder["session"] = c.session()
    d = s.heads_contrast(contrast, name=name, direction=direction, system_b2=system_b2, layers=parse_layers(layers),
                         max_tokens=max_tokens)
    fl = d["floors"]
    rows = d["top"]
    if sort != "z":
        from .heads import load_candidates
        rows = sorted((x for x in load_candidates(s, d["name"]) if x[sort] is not None), key=lambda x: -x[sort])
    lines = [f"{d['path']}（{d['n_heads']} 个注意力头、{d['n_prompts']} 个提示词（有触发词 {d['n_with_triggers']}）、"
             f"方向 {d['direction'] or '无'}、{d['seconds']:.0f} 秒）",
             "基准值（中立之间的 p95）：" + "、".join(f"{k} {v:.3f}" for k, v in fl.items()),
             f"  {'序':>3} {'地址':>9} {'类型':>6} {'trigger':>8} {'pattern':>8} {'out':>6} {'dir_cos':>8} {'z':>6} {'null':>5}"]
    for i, x in enumerate(rows[:show], 1):
        lines.append(f"  {i:>3} {('L' + str(x['layer']) + ' H' + str(x['head'])):>9} {x['kind']:>6} "
                     f"{_metric(x['trigger_mass'], '+.3f'):>8} {_metric(x['pattern_shift'], '.3f'):>8} "
                     f"{_metric(x['out_shift'], '.2f'):>6} {_metric(x['dir_cos'], '+.3f'):>8} {_metric(x['z'], '.1f'):>6} "
                     f"{_metric(None if x['null_pct'] is None else x['null_pct'] * 100, '.0f'):>4}%")
    lines.append("读法：trigger 较大的注意力头负责“察觉”，dir_cos 较大的注意力头负责“写入人格方向”。"
                 "试用：gne steer --unit L:Hh:x0 / x2 --compare")
    return d, "\n".join(lines), 0


@gne_command(experts_app, "contrast", "experts contrast")
def experts_contrast(c: Common, holder: dict,
                     contrast: Path = typer.Option(..., "--contrast", help="对照集 YAML"),
                     name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用对照集的 name）"),
                     direction: Optional[str] = typer.Option(None, "--direction", help="用于 contrib_cos 的方向（默认为与对照集同名的方向，不存在时使用 l_out 的差）"),
                     system_b2: Optional[str] = typer.Option(None, "--system-b2", help="用于噪声基准值的另一中立 system"),
                     layers: str = typer.Option("all", "--layers", help="all / 10-16 / 1,5,9-12（仅测量 MoE 层）"),
                     max_tokens: int = typer.Option(48, "--max-tokens", help="比较用回复长度（以 system_a greedy 生成）"),
                     sort: str = typer.Option("z", "--sort", help="表格排序：z / usage_shift / weight_shift / contrib_cos / contrib_norm"),
                     show: int = typer.Option(20, "--show")):
    """分别用带人格（system_a）和中立（system_b）运行同一回复，逐 MoE 层专家测量选择方式与贡献差异并排序。
    基準値に取中立之间（system_b 与 system_b2）的差异。"""
    from .experts import METRICS, load_expert_candidates
    if sort not in ("z", *METRICS):
        raise GneError("BAD_ARGS", f"--sort 必须为 z / {' / '.join(METRICS)} 之一")
    s = holder["session"] = c.session()
    d = s.experts_contrast(contrast, name=name, direction=direction, system_b2=system_b2, layers=parse_layers(layers),
                           max_tokens=max_tokens)
    rows = d["top"] if sort == "z" else sorted(load_expert_candidates(s, d["name"]),
                                               key=lambda x: -(abs(x[sort]) if sort != "contrib_norm" else x[sort]))
    lines = [f"{d['path']}（{d['n_experts']} 个专家、{d['n_prompts']} 个提示词、方向 {d['direction'] or 'l_out 的差'}、{d['seconds']:.0f} 秒）",
             "基准值（中立之间的 p95）：" + "、".join(f"{k} {v:.3f}" for k, v in d["floors"].items()),
             f"  {'序':>3} {'地址':>8} {'选择率 A→B':>12} {'usage':>7} {'weight':>7} {'cos':>6} {'norm':>6} {'z':>5} {'null':>5}"]
    for i, x in enumerate(rows[:show], 1):
        lines.append(f"  {i:>3} {('L' + str(x['layer']) + ' E' + str(x['expert'])):>8} {x['rate_a']:5.2f}→{x['rate_b']:<5.2f} "
                     f"{x['usage_shift']:+7.3f} {x['weight_shift']:+7.3f} {x['contrib_cos']:+6.2f} {x['contrib_norm']:6.2f} "
                     f"{x['z']:5.1f} {x['null_pct'] * 100:4.0f}%")
    lines.append("读法：usage 较大的专家会在“人格状态下被调用”，cos 较大的专家会“写入人格方向”。"
                 "试用：gne steer --unit L:Ee:x0（消除）/ L:Ee:x2（增强）--compare")
    return d, "\n".join(lines), 0


@gne_command(experts_app, "sweep", "experts sweep")
def experts_sweep(c: Common, holder: dict, layer: int = typer.Option(..., "--layer", "-l", help="MoE 层"),
                  experts: Optional[str] = typer.Option(None, "--experts", help="要试的专家（例：0,3,7。默认全部）"),
                  ks: str = typer.Option("0,2", "--ks", help="专家输出的倍率（0 = 消除，2 = 增强）"),
                  design: str = typer.Option("quick", "--design", help="configs/designs.yaml 中的设计（仅使用提示词）"),
                  prompt_set: str = typer.Option("en", "--prompt-set"),
                  max_tokens: int = typer.Option(48, "--max-tokens"),
                  run: Optional[str] = typer.Option(None, "--run", help="记录名称（默认 L<层>-experts-<设计>）"),
                  show: int = typer.Option(15, "--show"), yes: bool = _YES):
    """通过消除或增强各层专家的缩放补丁生成，并按词语出现方式排序（每个专家都会重新读取模型）。
    零假设为同一层所有专家的分布（null = mass 小于该专家的专家所占比例）。"""
    s = holder["session"] = c.session()
    exs = [int(x) for x in experts.split(",")] if experts else None
    kk = tuple(float(x) for x in ks.split(","))
    n = len(exs) if exs else s.weights.moe_layer(layer).n_expert
    _gate(s, "experts sweep", {"n": n * len(kk), "max_tokens": max_tokens}, yes, None)
    d = s.experts_sweep(layer, ks=kk, design=design, prompt_set=prompt_set, max_tokens=max_tokens, experts=exs, run=run)
    lines = [f"{d['path']}（L{layer}、{d['n_experts']} 个专家 × 倍率 {d['ks']}、重新读取平均 {d['reload_s']['mean']:.2f} 秒、{d['seconds']:.0f} 秒）"]
    for u in d["top"][:show]:
        lines.append(f"  {u['rank']:>3}. L{layer} E{u['expert']:<3} mass {u['mass']:5.1f}  null {u['null_pct'] * 100:3.0f}%  "
                     + " ".join(w[0] for w in u["words"][:8]))
    lines.append("试用：gne steer --unit L:Ee:x0 / x2 --compare；专家档案可用 gne experts show L E 查看")
    return d, "\n".join(lines), 0


@gne_command(experts_app, "show", "experts show")
def experts_show(c: Common, holder: dict, layer: int = typer.Argument(..., help="第 L 层"),
                 expert: int = typer.Argument(..., help="专家编号"),
                 top: int = typer.Option(20, "--top", help="神经元排名数量")):
    """单个专家的档案（使用统计、常被选中的 token、对照分析排名、神经元排名）。"""
    s = holder["session"] = c.session()
    d = s.expert(layer, expert, top=top)
    lines = [f"L{layer} E{expert}  从 {d['n_expert']} 个专家中选择 {d['n_expert_used']} 个（{d['routing']}）、宽度 {d['n_ff']}"
             + (f"、路由器偏置 {d['router_bias']:+.4f}" if d["router_bias"] is not None else "")]
    u = d["usage"]
    if u:
        lines.append(f"使用：选择率 {u['rate']:.1%}（{u['n_routed']}/{u['n_tokens']} token{'' if u['reliable'] else '，样本较少，分位数仅供参考'}）、"
                     f"平均权重 {u['weight_mean']:.3f}")
        lines.append("常被选中的 token：" + " ".join(f"{x['token']!r}×{x['count']}" for x in u["top_tokens"]))
    else:
        lines.append("无使用统计（可用 gne stats act --layers 创建）")
    for x in d["contrasts"]:
        lines.append(f"对照分析 {x['name']}：# {x['rank']}/{x['of']}  选择率 {x['rate_a']:.2f}→{x['rate_b']:.2f}  "
                     f"usage {x['usage_shift']:+.3f}  cos {x['contrib_cos']:+.2f}  z {x['z']:.1f}")
    lines.append("神经元（按写入大小 q999 × ‖W_down[:, n]‖ 排序）：" +
                 ", ".join(f"N{x['neuron']}" for x in d["neurons"][:12]))
    return d, "\n".join(lines), 0


@gne_command(heads_app, "tf", "heads tf")
def heads_tf(c: Common, holder: dict,
             contrast: Path = typer.Option(..., "--contrast", help="对照集（用于生成回复的问题）"),
             direction: str = typer.Option(..., "--direction", help="要削弱的方向（gne direction 的名称）"),
             target: str = typer.Option(..., "--target", help="用于查找目标句子的正则表达式（包含匹配文字的句子为目标）"),
             layers: Optional[str] = typer.Option(None, "--layers", help="按层测量的层（例 1-29。省略时为 1～最后一层的前一层）"),
             layers_heads: Optional[str] = typer.Option(None, "--heads-layers", help="按注意力头测量的层。省略时为层 (a) 为正且不低于中位数的层"),
             s: float = typer.Option(10.0, "--s", help="削弱强度（proj 的 s）"),
             direction_layer: str = typer.Option("own", "--direction-layer", help="own（该注意力头所在层的方向）/ base（基准层的方向）"),
             side: str = typer.Option("a", "--side", help="生成回复的一侧：a（system_a / user_prompts。默认）/ b"),
             subset: str = typer.Option("all", "--subset", help="问题：all / even / odd"),
             span: str = typer.Option("sentence", "--span", help="目标：sentence（包含匹配的句子）/ match（仅匹配的文字）"),
             max_tokens: int = typer.Option(256, "--max-tokens", help="回复长度上限（只使用完成的回复）"),
             others: int = typer.Option(64, "--others", help="每条回复中其他 token 的数量"),
             name: Optional[str] = typer.Option(None, "--name", help="将结果写入 <root>/heads/<model_id>/<名称>.tf.json"),
             lora_when: str = _LORA_WHEN):
    """teacher forcing の目安で、層ごと → ヘッドごとに、方向成分を弱めたときの (a) 対象の文のトークンの対数確率の下がり方
    (それ以外のトークンの変化を引いたもの)、(b) それ以外のトークンの変化の絶対値、返事の終わりのトークンの変化を測る。
    gne heads pipeline の因果の確かめは基準層での射影で測るので、基準層より後ろのヘッドはこちらで確かめる。返事は生成しない。"""
    from .heads_tf import screen, summary_lines
    sess = holder["session"] = c.session()
    d = screen(sess, str(contrast), direction=direction, target=target, layers=layers, layers_heads=layers_heads, s=s,
               direction_layer=direction_layer, side=side, subset=subset, span=span, max_tokens=max_tokens, others=others, name=name,
               lora_when=lora_when)
    return d, "\n".join(summary_lines(d)), 0


@gne_command(heads_app, "attention", "heads attention")
def heads_attention(c: Common, holder: dict, text: str = typer.Option(..., "--text", "-t", help="要运行的文本"),
                    pos: int = typer.Option(-1, "--pos", help="查看的 token 位置（负数从末尾计）"),
                    layer: Optional[int] = typer.Option(None, "--layer"), head: Optional[int] = typer.Option(None, "--head"),
                    top: int = typer.Option(5, "--top"), chat: bool = typer.Option(False, "--chat", help="将 text 作为用户输入放入模板"),
                    system: Optional[str] = typer.Option(None, "--system", help="--chat 的 system")):
    """所选 token 在各注意力头中关注哪里（前 top 个）及逐头输出的范数（fires 的注意力头版）。"""
    s = holder["session"] = c.session()
    d = s.attention(text, pos=pos, layer=layer, head=head, top=top, system=system, chat=chat)
    lines = [f"{d['n_tokens']} 个 token、位置 {d['pos']} {d['tokens'][d['pos']]!r}"]
    rows = sorted(d["heads"], key=lambda x: -x["norm"])
    for x in rows[: (len(rows) if layer is not None else 30)]:
        t = " ".join(f"{y['token']!r}({y['weight']:.2f})" for y in x.get("top", []))
        lines.append(f"  L{x['layer']:<3} H{x['head']:<3} {x['kind']:<6} ‖out‖ {x['norm']:7.2f}  {t}")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "listen", "heads listen")
def heads_listen(c: Common, holder: dict, user: str = typer.Option(..., "--user", "-u", help="用户发言"),
                 heads: str = typer.Option(..., "--heads", help="要查看的注意力头（例：14:H0-3,16:H2，L:H* 表示该层全部注意力头）"),
                 system: Optional[str] = typer.Option(None, "--system", help="system（@FILE 表示从文件读取）"),
                 reply: Optional[str] = typer.Option(None, "--reply", help="回复（省略时以 greedy 生成）"),
                 max_tokens: int = typer.Option(64, "--max-tokens", help="生成回复时的长度"),
                 direction: Optional[str] = typer.Option(None, "--direction", help="用于测量贡献的方向（已保存名称；使用对应层的部分）"),
                 top: int = typer.Option(20, "--top")):
    """回复的 token 在所选注意力头中关注上下文的哪些 token，以及各 token 对方向的贡献（注意力 × 门控 × OV 的分解）。"""
    s = holder["session"] = c.session()
    if system and system.startswith("@"):
        system = Path(system[1:]).read_text(encoding="utf-8")
    d = s.heads_listen(user, heads=heads, system=system, reply=reply, max_tokens=max_tokens, direction=direction, top=top)
    hs = ",".join(f"L{x['layer']}H{x['head']}" for x in d["heads"])
    lines = [f"{d['n_tokens']} 个 token（回复从 {d['reply_start']} 开始）：{d['reply'][:160]!r}", f"注意力头 {hs}"]
    for k, x in d["by_role"].items():
        lines.append(f"  {k:<8} 注意力 {x['attn']:.3f}" + ("" if x["contrib"] is None else f"  贡献 {x['contrib']:+.4f}"))
    for L, x in (d["layers"] or {}).items():
        lines.append(f"L{L}：整层贡献 {x['contrib_total']:+.4f}（逐注意力头 " + " ".join(f"{v:+.3f}" for v in x["contrib_by_head"])
                     + f"）、分解误差 {x['check_rel_err'] if x['check_rel_err'] is not None else '—'}")
    for title, key in (("贡献排名", "top_contrib"), ("注意力排名", "top_attn")):
        if d[key]:
            lines.append(title + ": " + " ".join(f"{x['token']!r}({x['value']:+.3f})" for x in d[key]))
    return d, "\n".join(lines), 0


@gne_command(heads_app, "show", "heads show")
def heads_show(c: Common, holder: dict, layer: int = typer.Argument(..., help="层 L"),
               head: int = typer.Argument(..., help="注意力头编号"),
               lens: bool = typer.Option(True, "--lens/--no-lens", help="W_O 块的 logit lens（CPU，数秒起）")):
    """单个注意力头的档案（类型、对照分析排名、名称、已应用的 gain、W_O 块的 logit lens）。"""
    s = holder["session"] = c.session()
    d = s.head(layer, head, lens=lens)
    lines = [f"L{layer} H{head}" + (f"「{d['name']}」" if d["name"] else "") +
             f"  {d['kind']}、{d['n_head']} 个注意力头（K/V {d['n_head_kv']}）、宽度 {d['head_dim']}、{d['writer']} 的列 {d['block'][0]}:{d['block'][1]}"
             + (f"、K/V 组 {d['kv_group']}" if d["kv_group"] is not None else "")]
    for x in d["contrasts"]:
        lines.append(f"对照分析 {x['name']}：# {x['rank']}/{x['n_ranked']}  trigger {_metric(x['trigger_mass'], '+.3f')}  "
                     f"pattern {_metric(x['pattern_shift'], '.3f')}  out {_metric(x['out_shift'], '.2f')}  "
                     f"dir_cos {_metric(x['dir_cos'], '+.3f')}  z {_metric(x['z'], '.1f')}")
    if d["gain_k"]:
        lines.append("已应用 gain：" + ", ".join(f"×{k:g}" for k in d["gain_k"]))
    if d["logit_lens"]:
        ll = d["logit_lens"]
        lines.append(f"W_O 块的 logit lens（第一奇异值占比 {ll['sv_share']:.0%}）：")
        for i, cp in enumerate(ll["components"], 1):
            lines.append(f"  主成分 {i}：↑ {_toks(cp['up_tokens'])}\n{'':11}↓ {_toks(cp['down_tokens'])}")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "query", "heads query")
def heads_query(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"), head: int = typer.Option(..., "--head"),
                direction: str = typer.Option(..., "--direction", help="人格方向（gne direction 的名称）。仅在该方向存在时生效"),
                seek: Path = typer.Option(..., "--seek", help="含有要寻找的词（triggers）的对照集 YAML"),
                scales: str = typer.Option("0,0.5,1,2,4", "--scales")):
    """（实验性，CHANGE-04 E）向注意力头的 Q 加入 rank-1 LoRA，使其仅在人格方向存在时才去查看触发词。
    对每个 scale，测量该头在有/无人格时对触发词的关注（V17）。配方写法为
    {layer, kind: head, head, mode: query, direction, seek, scale}。"""
    s = holder["session"] = c.session()
    d = s.heads_query(layer, head, direction=direction, seek=seek, scales=_doses(scales))
    lines = [f"L{layer} H{head}（K/V 组 {d['kv_group']}、u 为维度 {d['dims'][0]}～{d['dims'][1] - 1} 的 {d['dims'][2]} 个分量、"
             f"触发词 token {d['n_trigger_tokens']}、{d['seconds']:.0f} 秒）",
             f"v·norm(x)（开始写回复的位置）：有人格 {d['v_mean_a']:.2f} / 无人格 {d['v_mean_b']:.2f}",
             f"  {'scale':>6} {'有':>8} {'无':>8} {'其他头的最大变化':>12}"]
    for r in d["rows"]:
        lines.append(f"  {r['scale']:>6g} {r['head_a']:>8.4f} {r['head_b']:>8.4f} {r['others_shift_max']:>12.4f}")
    lines.append(("单调增加" if d["monotonic"] else "并非单调") +
                 f"（有 {d['gain_a']:+.3f}、无 {d['gain_b']:+.3f}）")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "name", "heads name")
def heads_name(c: Common, holder: dict, layer: int = typer.Argument(...), head: int = typer.Argument(...),
               name: str = typer.Argument("", help="名称（留空则删除）")):
    """为注意力头命名（以 "L:Hh" 写入与神经元相同的 names）。"""
    s = holder["session"] = c.session()
    d = s.set_head_name(layer, head, name)
    return d, f"L{layer} H{head}：{name or '（已删除名称）'}", 0


@gne_command(app, "neuron")
def neuron(c: Common, holder: dict, layer: int = typer.Argument(..., help="层 L"),
           n: int = typer.Argument(..., help="神经元编号"),
           rollouts: int = typer.Option(4, "--rollouts", help="档案中包含的 rollout 数量"),
           compute: bool = typer.Option(False, "--compute", help="仅为该神经元计算缺失的 logit lens / steer lens")):
    """单个神经元的档案（汇总已有全部信息）。"""
    s = holder["session"] = c.session()
    d = s.neuron(layer, n, rollouts=rollouts, compute=compute)
    lines = [f"L{layer} N{n}" + (f"「{d['name']}」" if d["name"] else "") + f"  ‖W_down‖={d['down_norm']:.3f}",
             "coverage: " + ", ".join(f"{k} {'○' if v else '×'}" for k, v in d["coverage"].items())]
    sw = d["sweep"]
    if sw:
        lines.append(f"sweep({sw['run']}、{sw['design']}): #{sw['rank']}/{sw['n_ranked']}  mass {sw['mass']:.2f}  "
                     f"null {sw['null_pct']:.0%}  词 " + ", ".join(f"{w}({cnt})" for w, cnt, _ in sw["words"][:8]))
        for r in sw["rollouts"]:
            lines.append(f"  [{r['prompt']} {r['dose']:+}] {r['text'][:150]!r}")
    if d["steer_lens"]:
        st = d["steer_lens"]
        lines.append(f"steer lens: KL+ {st['kl_up']:.3f}({st['pct_up']:.0%}) KL- {st['kl_down']:.3f}({st['pct_down']:.0%})"
                     f"  对照 p95 {st['kl_null_p95'] or 0:.3f}\n  + {_toks(st['up'])}\n  - {_toks(st['down'])}")
    if d["logit_lens"]:
        lg = d["logit_lens"]
        lines.append(f"logit lens(peak z {lg['peak_z']:.1f}):\n  ↑ {_toks(lg['up'])}\n  ↓ {_toks(lg['down'])}")
    for name, v in d["directions"].items():
        lines.append(f"反向查找 {name}：cos {v['cos']:+.3f}（层内第 {v['rank_in_layer']} 位）")
    if d["activation"]:
        a = d["activation"]
        lines.append(f"激活值：absmax {a['absmax']:.3g}  q999 {a['q999']:.3g}  rms {a['rms']:.3g}")
    for wr in d.get("writers", []):
        lines.append(f"写入器 {wr['name']}：对方向 L{wr['ref_layer']} 的贡献 {wr['share']:+.2%}（#{wr['rank']}/{wr['n_ranked']}）、"
                     f"激活 A {wr['act_a']:+.2f} / B {wr['act_b']:+.2f}")
    for e in d["evals"]:
        how = f"x{e['k']:g}" if e["mode"] == "gain" else f"{e['dose']:+g}"
        ship = "无可发布倍率" if e["max_shippable_dose"] is None else f"可发布的最大倍率 {e['max_shippable_dose']:g}"
        top = e["at_max"]
        lines.append(f"eval {e['name']}（{how}、when={e['when']}、单元 {e['n_units']}）：{ship}"
                     + (f"、倍率 {top['dose']:g} 时能力 −{top['capability_drop_pt']:.1f}pt、新词 {top['novelty']:.2f}" if top else ""))
    if d["gain_k"]:
        lines.append("曾应用的 gain：" + " ".join(f"x{k:g}" for k in d["gain_k"]))
    return d, "\n".join(lines), 0


@app.command("mcp")
def mcp_cmd(ctx: typer.Context,
            model: Optional[Path] = typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF 文件"),
            ui_url: Optional[str] = typer.Option(None, "--ui-url", help="gne serve 的 URL（用于 ui_* 工具）"),
            root: Optional[Path] = typer.Option(None, "--root", envvar="GNE_ROOT"),
            n_gpu_layers: Optional[int] = typer.Option(None, "--n-gpu-layers",
                                                       help="加载到 GPU 的层数（-1 = 全部）。与 gne serve 同时运行时设为 0 可把 GPU 让给 UI")):
    """MCP 服务器（stdio）。从 Claude Code 用 `claude mcp add gne -- gne mcp --model <path>` 连接。"""
    from .mcp_server import main as mcp_main
    c: Common = ctx.obj or Common()
    path = model or c.model
    if path is None:
        print("错误[BAD_ARGS]：请指定 --model", file=sys.stderr)
        raise typer.Exit(2)
    mcp_main(str(path), root=str(root or c.root) if (root or c.root) else None, ui_url=ui_url,
             n_gpu_layers=c.n_gpu_layers if n_gpu_layers is None else n_gpu_layers, n_ctx=c.n_ctx, seed=c.seed)


@app.command("serve")
def serve_cmd(ctx: typer.Context,
              model: Optional[Path] = typer.Option(None, "--model", "-m", envvar="GNE_MODEL", help="GGUF 文件"),
              port: int = typer.Option(8791, "--port"),
              host: str = typer.Option("127.0.0.1", "--host", help="仅限本地（127.0.0.1）"),
              root: Optional[Path] = typer.Option(None, "--root", envvar="GNE_ROOT"),
              openai: bool = typer.Option(False, "--openai", help="同时提供 OpenAI 兼容的 /v1/chat/completions（配方和 when 由 gne 指定，§6.15）"),
              mmproj: Optional[Path] = typer.Option(None, "--mmproj", envvar="GNE_MMPROJ",
                                                    help="用于音频输入（input_audio）的 mmproj（默认使用模型同目录下的 mmproj*.gguf）")):
    """Web UI(http://127.0.0.1:8791)。"""
    from .ui.server import serve
    c: Common = ctx.obj or Common()
    path = model or c.model
    if path is None:
        print("错误[BAD_ARGS]：请指定 --model", file=sys.stderr)
        raise typer.Exit(2)
    try:
        print(f"gne serve: http://{host}:{port}/" + (f"  (OpenAI 兼容：http://{host}:{port}/v1)" if openai else ""), file=sys.stderr)
        serve(path, host=host, port=port, root=root or c.root, n_gpu_layers=c.n_gpu_layers, n_ctx=c.n_ctx, seed=c.seed,
              openai=openai, mmproj=mmproj or c.mmproj)
    except GneError as e:
        print(f"错误[{e.code}]：{e.message}", file=sys.stderr)
        raise typer.Exit(2) from e



# --- CHANGE-06: ヘッドの方向成分の射影 ----------------------------------------------------------------------

def _ints(text: Optional[str]) -> Optional[list[int]]:
    if text is None or text == "":
        return None
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise GneError("BAD_ARGS", f"{text!r} 必须是逗号分隔的整数（例 38,50,62）") from e


def _f(x, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


@gne_command(direction_app, "score", "direction score")
def direction_score(c: Common, holder: dict,
                    name: str = typer.Option(..., "--name", help="方向名称（由 gne direction 创建）"),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集 YAML（默认使用创建方向时的对照集）"),
                    layers: Optional[str] = typer.Option(None, "--layers", help="要测量的层（例 38,50,62。默认全部层；无干预时记录 cohen_d 最大的层作为基准层）"),
                    positions: str = typer.Option("last", "--positions", help="测量位置：last / last:K（最后 K 个 token）/ assistant（生成提示词的 token）"),
                    recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                    side: str = typer.Option("both", "--side", help="both / A / B"),
                    subset: str = typer.Option("all", "--subset", help="all / even(测量用)/ odd(确认用)"),
                    set_base: Optional[int] = typer.Option(None, "--set-base", help="手动指定并记录基准层"),
                    record: Optional[bool] = typer.Option(None, "--record/--no-record", help="将 cohen_d 最大的层记录为基准层（默认只在尚无记录时）")):
    """速い指標(CHANGE-06 B): 生成せず、対照集合の A 側・B 側をプロンプトの最後まで読ませて、層ごとに方向への射影の値
    (残差 · r̂_L)を測る。--unit / --recipe を渡すと、その介入での射影の値の変化と、残差の差の方向成分・直交成分(drift_par / drift_orth)も出す。"""
    s = holder["session"] = c.session()
    d = s.direction_score(name, contrast=contrast, layers=_ints(layers), positions=positions, units=unit,
                          recipe=recipe, side=side, subset=subset, set_base=set_base, record_base=record)
    iv = d["intervention"] is not None
    sides = [x for x in "AB" if x in d["n"]]
    head = f"  {'层':>4} {'d':>6} " + " ".join(f"{x + ' 平均':>9} {'sd':>6}" for x in sides) + f" {'cos基准':>7}"
    if iv:
        head += " │ " + " ".join(f"{x + ' 下降':>8} {x + ' 正交':>7}" for x in sides)
    lines = [f"方向 {d['direction']}（A {d['n'].get('A', 0)} / B {d['n'].get('B', 0)} 例，位置 {d['positions']}、"
             f"{d['subset']}、{d['seconds']:.1f} 秒）", head]
    for r in d["layers"]:
        line = f"  {r['layer']:>4} {_f(r['cohen_d'], '6.2f')} " + " ".join(
            f"{r[x]['mean']:>9.2f} {r[x]['sd']:>6.2f}" for x in sides) + f" {_f(r['cos_base'], '+7.2f')}"
        if iv:
            line += " │ " + " ".join(f"{r['drop'][x]:>+8.2f} {r['drift'][x]['orth']:>7.4f}" for x in sides)
        if r["layer"] == d["base_layer"]:
            line += "  ← 基准层" + ("（已记录）" if d["base_recorded"] else "")
        lines.append(line)
    if not iv:
        lines.append("下一步：用 gne heads causal --name " + d["direction"] + " 查找因果有效的注意力头")
    return d, "\n".join(lines), 0


# --- CHANGE-07: 鍵つきの書き込み(keyed write)--------------------------------------------------------------

_KEY_POS = (("写入位置: response / assistant / last / last:K / "
        "before:<正则表达式>(在与推理时相同上下文的回复中，匹配字符的紧前方。写入位置的取法 (b))。默认为对照集的 positions，没有则为 "
        "response "))
_KEY_POS_B = "不希望写入的位置(默认: before:<re> 时为 not-before:<re>，否则与写入位置相同的指定)"
_KEY_REPLIES_A = ("供读取写入侧回复的文件(YAML / JSON，与问题等长的列表或 {问题: 回复})。before:<re> 时写入位置与不希望写入位置在同一回复中，因此只传入一个")
_KEY_REPLIES_B = "供读取不希望写入侧回复的文件"
_KEY_IV = "在应用此干预的状态下捕获(配方 YAML、已保存配方的名称，或单元的写法。可多个)"
_REPLY_KIND = {"given": "给定", "generated": "生成"}


def _iv_arg(iv: Optional[list[str]]):
    """--iv → keyed_build.intervention に渡す形: レシピのパスか保存したレシピの名前 1 つ、またはユニットの書き方のリスト。"""
    if not iv:
        return None
    if len(iv) == 1 and (Path(iv[0]).exists() or ":" not in iv[0]):
        return iv[0]
    return list(iv)


def _floats(text: str, opt: str) -> list[float]:
    try:
        return [float(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise GneError("BAD_ARGS", f"{opt} {text!r} 应为逗号分隔的数字(例 1,2)") from e


def _fc(x, spec: str) -> str:
    """表の列: 数を spec(例 '>8.3f')で書き、None は同じ幅の —。"""
    return format("—", spec.split(".")[0]) if x is None else format(x, spec)


def _target_who(target: str) -> str:
    """鍵の書き込み先(ffn / attn / shared / expert:e)→ ユニットの記法の書き方(ffn / attn / S / Ee)。"""
    if target.startswith("expert:"):
        return f"E{target.split(':', 1)[1]}"
    return _keyed_who(target)


def _replies_text(replies: dict | None) -> str:
    if not replies:
        return ""
    return "、回复 " + "、".join(f"{g} {_REPLY_KIND.get(v, "无")}" for g, v in replies.items())


_KEY_FIT = ("键的构建方式：mean（默认。现有做法 = 从目标位置状态的平均值中，去除不希望写入位置也会出现的成分）/ "
            "ridge（最小二乘键。把每个位置分别作为一行，用闭式解求出在目标写入位置返回 1、在不希望写入位置返回 0 的键。"
            "不希望写入位置的权重按“场景组 × 位置分段”的每个单元格相同。仅适用于 FiSH 的位置键 = --target mlpin --positions pos:<范围>）")
_KEY_C = "--key-fit ridge 的正则化强度（矩阵对角线平均值的多少倍。例如 1）。省略时，只用建键问题按问题为单位做 5 折交叉验证，从 0.01、0.1、1、10、100 中决定"
_KEY_CONV = ("--key-fit ridge 时，把会话形式也加入单元格（single = 不带 system 的单轮 / multi_turn = 多轮 / system = 带 system / "
             "system_multi_turn = 带 system 的多轮）（默认不加入。docs/fish.md §3“混合会话形式”）")
_KEY_CRIT = ("--key-fit ridge 时，将决定性单元格（dont_touch 组中与键打开位置同类的位置）的权重乘以多少（默认 1 = 不变。例如 10）。"
             "仅在逐把创建键时使用")
_KEY_FPMAX = ("--key-fit ridge 时，若交叉验证中各决定性单元格的误检出（键输出 > 0.4 的比例。按单元格平均）超过此比例，"
              "则缩小键直到不超过（例如 0.02。默认不缩小）。仅在逐把创建键且省略 --key-c 时使用")
_TARGET_REPLY = ("--key-fit ridge 时，只把目标场景回复中与此正则表达式匹配的内容作为目标场景（例如 '^◇'。"
                 "优先于对照集的 target_reply。未匹配的回复作为 scene_other 组归入不希望写入侧）")
_PRIOR_MT = "用无干预模型填充对照集中前文回复（assistant 的 content: null）时的上限（默认 256）"


def _ridge_lines(d: dict) -> list[str]:
    """最小二乗の鍵の追加の記録(会話の形・target_reply・縮め方・決め手のセルの誤検出)を数行に。"""
    ri = d.get("ridge") or {}
    out = []
    forms = ri.get("forms") or {}
    if len(forms) > 1 or ri.get("conv_cells"):
        out.append("  会话形式: " + "、".join(f"{k} {v} 问" for k, v in forms.items()) + ("(单元格中也加入了形式)" if ri.get("conv_cells") else ""))
    tr = ri.get("target_reply")
    if tr:
        out.append(f"  target_reply {tr['pattern']!r}: 匹配的回复 {tr['matched']}、未匹配的回复 {tr['other']}(scene_other)")
    if ri.get("crit"):
        out.append(f"  决定性单元格权重 ×{ri['crit']:g}(决定性行 {ri.get('decisive_rows')})")
    for L, x in sorted((ri.get("shrink") or {}).items(), key=lambda kv: int(kv[0])):
        out.append(f"  L{L}: 决定性单元格误检出 {x['fp_before']:.3f} → {x['fp_after']:.3f}(键 ×{x['scale']:.3f}。"
                   f"写入位置中 ≥0.8 的比例 {x['want_before']:.3f} → {x['want_after']:.3f})")
    for L, tab in sorted((ri.get("cv_cells") or [{}])[0].items(), key=lambda kv: int(kv[0])) if ri.get("cv_cells") else []:
        dec = [c for c in tab if c.get("decisive")]
        want = [c for c in tab if c.get("want")]
        if want:
            out.append(f"  L{L}(交叉验证): 写入位置中 ≥0.8 " + "、".join(f"{c['group']} {c['bin']} {c['rate']:.3f}" for c in want)
                       + ("。决定性单元格中 >0.4 " + "、".join(f"{c['group']} {c['rate']:.3f}" for c in dec[:6]) if dec else ""))
    return out


@gne_command(direction_app, "key", "direction key")
def direction_key(c: Common, holder: dict,
                  contrast: Path = typer.Option(..., "--contrast", help="对照集 YAML(system_a、system_b 与问题，可选 dont_touch、positions、replies。例 configs/contrast/zundamon_endings.yaml)"),
                  layers: str = typer.Option(..., "--layers", help="创建键的层(必需。例 8,14,20 / 10-16。Q 的基底按层创建，因此不默认全层。最终层与 MTP 层不可用)"),
                  name: Optional[str] = typer.Option(None, "--name", help="键的名称(默认为对照集的 name)。保存到 <root>/keys/<model_id>/<名称>.npz"),
                  positions: Optional[str] = typer.Option(None, "--positions", help=_KEY_POS),
                  positions_b: Optional[str] = typer.Option(None, "--positions-b", help=_KEY_POS_B),
                  skip: Optional[int] = typer.Option(None, "--skip", help="从回复开头丢弃的 token 数(默认为对照集的 skip，没有则为 0)"),
                  max_tokens: int = typer.Option(96, "--max-tokens", help="生成回复时的长度"),
                  q_mode: str = typer.Option("examples", "--q-mode", help=("构成 Q(不希望写入位置与 dont_touch 的激活所张成子空间的基底)的行: examples(每个样本的平均，默认)/ "
        "means(每组的平均。效果好但选择性粗)/ samples(token 的激活。选择性高但较重) ")),
                  q_energy: float = typer.Option(0.99, "--q-energy", help="Q 的截断(奇异值平方的累计比例)"),
                  q_max_rank: Optional[int] = typer.Option(None, "--q-max-rank", help="Q 的秩上限"),
                  q_max_samples: int = typer.Option(4096, "--q-max-samples", help="--q-mode samples 使用的 token 上限(超过则抽样)"),
                  subset: str = typer.Option("even", "--subset", help="使用的问题: even(默认。key-check 用 odd 确认)/ odd / all"),
                  pseudo: int = typer.Option(16, "--pseudo", help="比较用键(将写入侧、不希望写入侧的标签按样本打乱，用相同步骤创建的键)的数量。打乱由 --seed 决定"),
                  replies_a: Optional[Path] = typer.Option(None, "--replies-a", help=_KEY_REPLIES_A),
                  replies_b: Optional[Path] = typer.Option(None, "--replies-b", help=_KEY_REPLIES_B),
                  iv: Optional[list[str]] = typer.Option(None, "--iv", help=_KEY_IV),
                  target: str = typer.Option("ffn", "--target", help=("写入目标: mlpin(用于计算生成的神经元。dense 的 MLP 输入 = 归一化后的空间。回复位置的键写成 --positions pos:1-3)/ ffn(dense 的 ffn_down 输入)/ attn(attn_output、ssm_out 的输入 = 注意力头输出的拼接)/ "
        "shared(MoE 层的 shared expert 的 ffn_down_shexp 输入)/ expert:e(ffn_down_exps 中专家 e "
        "的输入。仅在专家 e 被选中的位置创建) ")),
                  dont_touch_start: Optional[bool] = typer.Option(None, "--dont-touch-start/--no-dont-touch-start", help="dont_touch 各群问题的、开始写回复紧前方的位置也加入 Q(默认为对照集的 dont_touch_start，没有则加入)。不希望写入侧问题的此位置不加入"),
                  key_fit: str = typer.Option("mean", "--key-fit", help=_KEY_FIT),
                  key_c: Optional[float] = typer.Option(None, "--key-c", help=_KEY_C),
                  key_conv_cells: bool = typer.Option(False, "--key-conv-cells", help=_KEY_CONV),
                  key_crit: Optional[float] = typer.Option(None, "--key-crit", help=_KEY_CRIT),
                  key_fp_max: Optional[float] = typer.Option(None, "--key-fp-max", help=_KEY_FPMAX),
                  target_reply: Optional[str] = typer.Option(None, "--target-reply", help=_TARGET_REPLY),
                  prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """创建 keyed write 的键 κ_L（CHANGE-07）。将目标写入位置的激活平均值 μ_L 与不希望写入位置及 dont_touch 的
    激活所张成的空间 Q_L 正交，归一化为 κ_Lᵀμ_L = 1 后保存（与方向分开的文件）。键在无干预状态下创建（--iv 仅用于叠加）。
    创建后，用 gne direction key-check 在未用于创建的示例（默认 subset odd）上确认分离效果。
    --key-fit ridge 会用最小二乘法创建 FiSH 的位置键（--target mlpin --positions pos:<范围>）（docs/fish.md §3。不能用于 keyed write 的键）。"""
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "请在 --layers 中指定层(不能使用 all)", "例 --layers 8,14,20")
    s = holder["session"] = c.session()
    d = s.direction_key(contrast, name=name, layers=Ls, positions=positions, positions_b=positions_b, skip=skip,
                        max_tokens=max_tokens, q_mode=q_mode, q_energy=q_energy, q_max_rank=q_max_rank,
                        q_max_samples=q_max_samples, subset=subset, pseudo=pseudo, replies_a=replies_a,
                        replies_b=replies_b, iv=_iv_arg(iv), target=target, seed=c.seed, dont_touch_start=dont_touch_start,
                        progress=s.progress, key_fit=key_fit, key_c=key_c, key_conv_cells=key_conv_cells, key_crit=key_crit,
                        key_fp_max=key_fp_max, target_reply=target_reply, prior_max_tokens=prior_max_tokens)
    d.pop("warnings", None)                        # 警告はエンベロープの warnings に入っている
    n = d["counts"]
    moe = any("rows_a" in r for r in d["layers"])            # 書き込み先 shared・expert:e の鍵(層ごとの行の数を出す)
    how = "与推理时相同上下文的回复" if d["mode"] == "same" else "system、recipe 的上下文"
    lines = [f"{d['path']}(键 {d['name']}、写入目标 {d['target']}、写入位置为{how}(mode {d['mode']})、{d['seconds']:.1f} 秒)",
             f"  位置: 写入位置 {d['positions']}、不希望写入位置 {d['positions_b']}、skip {d['skip']}、subset {d['subset']}、"
             + ("键的构建方式 ridge（最小二乘，按单元格加权）" if d.get("key_fit") == "ridge" else f"q_mode {d['q_mode']}") + f"、比较用键 {d['n_pseudo']} 个",
             f"  示例: 写入侧 {n['a']} 个({n['rows_a']} 位置，包含写入位置的样本 {d['matched']['A']}/{d['matched']['of']})、不希望写入侧 {n['b']} 个({n['rows_b']} 位置)" + (f"、dont_touch {n['dt']} 个({n['rows_dt']} 位置)" if n.get("dt") else "")
             + _replies_text(d.get("replies"))]
    ds_ = d.get("dont_touch_start")
    if ds_ and ds_.get("on") and ds_.get("groups"):          # dont_touch の質問の、返事を書き始める直前の位置を Q に入れた行
        lines.append(f"  dont_touch 问题的、开始写回复紧前方的位置: 已将 {ds_['rows']} 行加入 Q("
                     + "、".join(f"{g} {r}" for g, r in ds_["groups"].items()) + ")")
    elif ds_ and not ds_.get("on") and d.get("dont_touch"):
        lines.append("  dont_touch 问题的、开始写回复紧前方的位置: 未加入 Q(--no-dont-touch-start 或对照集的 dont_touch_start: false)")
    rs = d.get("reply_start")
    if rs:                                                   # mode same: 書き込みたい位置のうち返事の冒頭にあるもの
        lines.append(f"  回复开头: 写入位置中的 {rs['rows']} / {rs['rows_a']} 是决定回复最初 {rs['k']} 个 token 的位置"
                     + (f"(L{rs['layer']})" if rs.get("layer") is not None else "")
                     + f"、占 μ 的权重 {rs['share'] * 100:.0f}%"
                     + (f"(将开始写回复紧前方的位置加入 Q 的 dont_touch: {', '.join(rs['dont_touch_starts'])})" if rs["dont_touch_starts"] else ""))
    lines += [f"  {'层':>4} {'kn':>6} {'放大率':>7} {'q_rank':>6} {'创建时AUC':>9}"
             + (f" {'rows_a':>6} {'rows_b':>6} {'gate_a':>7}" if moe else "")]
    for r in d["layers"]:
        lines.append(f"  {r['layer']:>4} {r['kn']:>6.3f} {r['gain']:>7.2f} {'—' if r['q_rank'] is None else r['q_rank']:>6} {_fc(r['build_auc'], '>9.3f')}"
                     + (f" {r['rows_a']:>6} {r['rows_b']:>6} {_fc(r.get('gate_a'), '>7.3f')}" if moe else "")
                     + ("  ← 弱(kn < 0.05，容易泄漏到不希望写入的位置)" if r["weak"] else ""))
    lines.append(("  kn = 1/(‖κ‖‖μ‖)、放大率 = 1/kn（最小二乘键没有 Q，因此不显示 q_rank）" if d.get("key_fit") == "ridge" else
                  "  kn = ‖k‖/‖μ‖（越接近 1，目标写入位置的平均值越位于不希望写入位置子空间之外）、放大率 = 1/kn")
                 + ("。rows_a、rows_b = 该层中存在写入目标行的写入位置、不希望写入位置的数量(专家仅为被选中的位置)，gate_a = 写入位置处 gate、router 权重的平均(LoRA 的 B 除以此值)" if moe else ""))
    for x in d["dropped"]:
        lines.append(f"  L{x['layer']}: 已排除({x['error']})")
    lines += [f"注: {t}" for t in d["notes"]]
    if d.get("samples"):
        lines.append(f"回复示例: {d['samples'][0][:120]!r}")
    lines.append(f"下一步: gne direction key-check --key {d['name']} --contrast {contrast}(默认 subset odd = 创建时未使用的样本)")
    return d, "\n".join(lines), 0


def _start_rho_text(sr: dict | None) -> str:
    """key-check の層の start_rho を 1 行に: 群ごとの、返事の冒頭の位置 0(返事を書き始める直前の位置)での ρ の中央値。"""
    if not sr:
        return ""
    items = ([("不希望写入侧", sr["B"])] if sr.get("B") else []) + list((sr.get("dont_touch") or {}).items())
    out = [f"{g} {_f(v['median'][0], '+.2f')}" for g, v in items if v.get("median") and v["median"][0] is not None]
    return "、".join(out)


_TOKEN = ("token（能成为单个 token 的文本、特殊 token 写法 '<|im_end|>'，或 #<ID>）。可重复指定（多个时取行平均）")
_TOKEN_MINUS = "要减去的 token（可重复。减去其行平均 = 与要添加 token 的差方向）"
_RBAR = "直接传入 r̄（最终层输出在归一化前的 rms 中位数）。省略时在 --contrast 输入的位置 0 测量"


@gne_command(direction_app, "token", "direction token")
def direction_token(c: Common, holder: dict,
                    token: list[str] = typer.Option(..., "--token", help=_TOKEN),
                    layers: str = typer.Option(..., "--layers", help="写入方向的层（例如 22 或 22,25。每层写入相同的 ±β·û）"),
                    delta: float = typer.Option(..., "--delta", help="目标 logit 上升量 Δ（例如 32）。用 β = Δ × r̄ ÷ ((γ⊙u)·û) 决定长度"),
                    name: str = typer.Option(..., "--name", help="方向名称（<root>/directions/<model_id>/<名称>.npz）"),
                    minus: Optional[list[str]] = typer.Option(None, "--minus", help=_TOKEN_MINUS),
                    down: bool = typer.Option(False, "--down", help="反向（−β·û。让该 token 更难出现的朝向）"),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="用于测量 r̄ 的输入对照集（目标侧和 dont_touch 全部输入的位置 0）。省略时使用 configs/prompts/default.yaml 的问题"),
                    rbar: Optional[float] = typer.Option(None, "--rbar", help=_RBAR)):
    """出力層の重み行列の、トークンの行から方向を作る(docs/fish.md §5「トークンの行の方向」)。u = 足すトークンの行の平均 − 引く
    トークンの行の平均、û = u ÷ ‖u‖。層の残差に β·û を足すと、足すトークンのロジットが約 Δ 上がる(後ろの層が変えないときの見積もり)。
    書いた方向は nw のユニット(L:Na+Nb:nw:a1@NAME#KEY&ONE)や L:dir:NAME:1 で使える。入力の振り分け(終了トークンで応答しない・
    マーカーで相づち)の作り方は docs/fish.md §5。どの層・どの Δ にするかは gne direction token-scan で選ぶ。"""
    s = holder["session"] = c.session()
    d = s.direction_token(token, layers=parse_layers(layers), delta=delta, name=name, minus=minus, down=down,
                          contrast=contrast, rbar=rbar)
    lines = [f"{d['path']}(token {d['token_text']}" + (f" − {d['minus_text']}" if d["minus"] else "") + f"、层 {d['layers']}"
             + ("、反向" if d["down"] else "") + ")",
             f"  Δ {d['delta']:g}、r̄ {d['rbar']:.4f}({d['rbar_from']})、(γ⊙u)·û {d['gdot']:.4f} → β {d['beta']:.3f}"]
    return d, "\n".join(lines), 0


@gne_command(direction_app, "token-scan", "direction token-scan")
def direction_token_scan(c: Common, holder: dict,
                         token: list[str] = typer.Option(..., "--token", help=_TOKEN),
                         contrast: Path = typer.Option(..., "--contrast", help="对照集（user_prompts = 想让其输出该 token 的输入，dont_touch = 不希望输出的输入）"),
                         layers: Optional[str] = typer.Option(None, "--layers", help="扫描的层（省略时为除最终层外的全部层）"),
                         minus: Optional[list[str]] = typer.Option(None, "--minus", help=_TOKEN_MINUS),
                         deltas: Optional[str] = typer.Option(None, "--deltas", help="尝试的 Δ（例如 2,4,8,16,32,64。默认 2～256 共 15 档）"),
                         need: float = typer.Option(0.95, "--need", help="在目标侧输入中，寻找使该比例以上的输入将 token 排名第一的最小 Δ"),
                         leaks: str = typer.Option("0.2,0.5", "--leaks", help="向 dont_touch 输入添加的倍率（所需 Δ 的多少倍）"),
                         rbar: Optional[float] = typer.Option(None, "--rbar", help=_RBAR)):
    """層の走査(生成しない)。層ごとに、狙う側の入力の位置 0(応答の最初のトークンを決める位置)にだけ β(Δ)·û を足し、トークンが
    1 位になる最小の Δ を探す。その Δ の 0.2 倍・0.5 倍を dont_touch の入力の位置 0 に足したときの、トークンが 1 位になった数・
    位置 0 の KL・1 位が変わった数も出す(キーが少し開いてしまったときの影響の目安)。入力の手前までを 1 回だけ読み、最後の
    トークンだけを読み直すので速い。"""
    from .tokendir import DELTAS, scan_lines
    s = holder["session"] = c.session()
    ds = [float(x) for x in deltas.split(",")] if deltas else list(DELTAS)
    d = s.direction_token_scan(token, contrast, layers=parse_layers(layers) if layers else None, minus=minus, deltas=ds, need=need,
                               leaks=[float(x) for x in leaks.split(",") if x.strip()], rbar=rbar)
    return d, "\n".join(scan_lines(d) + [f"({d['seconds']:.0f} 秒)"]), 0


@gne_command(direction_app, "key-check", "direction key-check")
def direction_key_check(c: Common, holder: dict,
                        key: str = typer.Option(..., "--key", help="键的名称(NAME~j 表示比较用键 j)"),
                        contrast: Optional[Path] = typer.Option(None, "--contrast", help="要确认的对照集(与创建相同则 --subset odd 为保留集)。省略时用键中保存的创建时样本测量(偏乐观的值)"),
                        subset: str = typer.Option("odd", "--subset", help="使用的问题: odd(默认)/ even / all。与创建重叠时 held_out: false"),
                        layers: Optional[str] = typer.Option(None, "--layers", help="测量层(默认为键的全部层)"),
                        positions: Optional[str] = typer.Option(None, "--positions", help="写入位置(默认为创建键时的值)"),
                        positions_b: Optional[str] = typer.Option(None, "--positions-b", help="不希望写入的位置(默认为创建键时的值)"),
                        skip: Optional[int] = typer.Option(None, "--skip", help="从回复开头丢弃的 token 数(默认为创建键时的值)"),
                        max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="生成回复时的长度(默认为创建键时的值)"),
                        replies_a: Optional[Path] = typer.Option(None, "--replies-a", help=_KEY_REPLIES_A),
                        replies_b: Optional[Path] = typer.Option(None, "--replies-b", help=_KEY_REPLIES_B),
                        iv: Optional[list[str]] = typer.Option(None, "--iv", help=_KEY_IV),
                        strict: bool = typer.Option(False, "--strict", help="若与创建时使用的样本重叠，则不测量并报错(BAD_ARGS)")):
    """鍵の分離の確認(CHANGE-07 C、生成なしで済む位置なら生成なし)。各位置で鍵の反応の強さ ρ = κᵀx を測り、層ごとに
    書き込みたい位置 対 書き込みたくない位置の AUC(例単位とトークン単位)、key-check の選択性(例ごとの ρ の平均の、
    書き込みたい位置 − 書き込みたくない位置)と比較用の鍵(ラベルをシャッフルして同じ手順で作った鍵)の p95、
    dont_touch の ρ の中央値を出す。作成に使った例と重なると held_out: false(甘い値)。判定の目安: 保留集合で選択性が
    比較用の鍵の p95 を超えること。"""
    s = holder["session"] = c.session()
    d = s.direction_key_check(key, contrast=contrast, subset=subset, layers=parse_layers(layers) if layers else None,
                              positions=positions, positions_b=positions_b, skip=skip, max_tokens=max_tokens,
                              replies_a=replies_a, replies_b=replies_b, iv=_iv_arg(iv), strict=strict,
                              progress=s.progress)
    d.pop("warnings", None)
    src = f"对照集 {d['contrast']}、subset {d['subset']}" if d["contrast"] else "键中保存的创建时样本"
    lines = [f"键 {d['key']}(写入目标 {d['target']}、{src}、mode {d['mode']}、写入位置 {d['positions']}、不希望写入位置 {d['positions_b']}、{d['seconds']:.1f} 秒)"]
    ov = d["overlap"]
    if d["held_out"]:
        lines.append(f"保留集: 是(创建时未使用的样本 {ov['n_checked']} 个)")
    else:
        why = ([f"同一对照集中 subset 重叠(创建 {ov.get('built_subset')}、确认 {ov.get('subset')})"] if ov.get("subset_overlap") else []) \
            + ([f"与创建相同的 (system, 问题) 有 {ov['hash_overlap']} 个"] if ov.get("hash_overlap") else [])
        lines.append("保留集: 否(" + "、".join(why or ["创建时使用的样本"]) + ")。AUC、选择性为偏乐观的值")
    dts = d.get("dont_touch_start") or {}
    has_dt = any(g.startswith("dt:") for g in d.get("counts") or {})
    if dts.get("on"):
        grp = "、".join(f"{g} {n} 个位置" for g, n in dts["groups"].items())
        lines.append(f"dont_touch 回复开始前的位置：与建键时相同进行了测量（{grp or '无'}。位于回复开头的 ρ 位置 0）")
    elif has_dt and dts.get("recorded") is False:
        lines.append("dont_touch 回复开始前的位置：这是没有记录的旧键，因此仅在进入 dont_touch 群的 positions 时测量")
    lines.append(f"  {'层':>4} {'AUC':>6} {'AUC(tok)':>8} {'选择性':>7} {'比较用p95':>7} {'比较用AUCp95':>10} {'二分AUC':>7}  判定")
    for r in d["layers"]:
        pa = (r["pseudo_auc_token"] if r["auc_token"] is not None else r["pseudo_auc"])["p95"]
        mark = {True: "○", False: "×"}.get(r["beats_pseudo"], "—")
        line = (f"  {r['layer']:>4} {_fc(r['auc'], '>6.3f')} {_fc(r['auc_token'], '>8.3f')} {_fc(r['selectivity'], '>7.3f')} "
                f"{_fc(r['pseudo_selectivity']['p95'], '>7.3f')} {_fc(pa, '>10.3f')} {_fc(r['b_split_auc'], '>7.3f')}  {mark}")
        dt = "、".join(f"{g} {_f(v, '+.3f')}" for g, v in (r.get("dont_touch_median") or {}).items())
        if dt:
            line += f"  dont_touch 的 ρ 中位数 {dt}"
        st = _start_rho_text(r.get("start_rho"))
        if st:
            line += f"  回复开头的 ρ {st}"
        if r["layer"] == d["best_layer"]:
            line += "  ← 最佳"
        lines.append(line)
    lines.append("  选择性 = key-check 的选择性(每个样本键反应强度 ρ 的平均，写入位置 − 不希望写入位置)。比较用p95、比较用AUCp95 = "
                 "比较用键的选择性、AUC 的 p95(AUC 若存在 token 级 AUC 则为 token 级)。判定 ○ = 选择性超过比较用键的 p95，且 AUC "
                 "> 0.5。二分AUC = 将不希望写入位置分成两组创建的键的 AUC(参考值)。回复开头的 ρ = 不希望写入侧、dont_touch "
                 "在开始写回复紧前方位置的 ρ 中位数(0.4 以上警告。dont_touch 的该位置，如果是建键时纳入 Q 的键，即使回复开头匹配 "
                 "positions 的正则表达式也会测量)")
    ab = d["all_beat_pseudo"]
    lines.append("在全部层超过比较用键: " + {True: "是", False: "否"}.get(ab, "无判定(没有比较用键或不希望写入位置)"))
    lines += [f"注: {t}" for t in d["notes"]]
    if not d["held_out"]:
        lines.append("下一步: 请用创建时未使用的样本(--subset odd 或另一对照集)重新测量")
    elif d["best_layer"] is not None and ab is not False:
        lines.append(f"下一步: gne steer --unit {d['best_layer']}:{_target_who(d['target'])}:keyed:a1@<方向>#{d['key']} -p \"…\" --compare 确认生成(α 为 raw，1 表示直接写入观测到的 A − B 差)")
    return d, "\n".join(lines), 0


@gne_command(direction_app, "keys", "direction keys")
def direction_keys(c: Common, holder: dict):
    """保存した鍵の一覧(<root>/keys/<model_id>/、CHANGE-07)。層・書き込み先・kn・作成の条件。"""
    s = holder["session"] = c.session()
    ks = s.keys()
    lines = [f"键 {len(ks)} 个" + ("" if ks else "(用 gne direction key --contrast <对照集> --layers <层> 创建)")]
    for k in ks:
        if "error" in k:
            lines.append(f"  {k['name']}: 无法读取({k['error']})")
            continue
        kn = " ".join(f"L{L}:{v:.2f}" for L, v in k["kn"].items())
        lines.append(f"  {k['name']}  {k['target']}  q_mode {k['q_mode']}  位置 {k['positions']}  subset {k['subset']}  比较用键 {k['n_pseudo']}  kn {kn}")
    return {"keys": ks}, "\n".join(lines), 0


@gne_command(direction_app, "key-experts", "direction key-experts")
def direction_key_experts(c: Common, holder: dict,
                          contrast: Path = typer.Option(..., "--contrast", help="对照集 YAML(与创建键时相同。例 configs/contrast/zundamon_endings.yaml)"),
                          layers: str = typer.Option(..., "--layers", help="要调查的 MoE 层(必需。例 6,12,18 / 10-16)"),
                          positions: Optional[str] = typer.Option(None, "--positions", help=_KEY_POS),
                          positions_b: Optional[str] = typer.Option(None, "--positions-b", help=_KEY_POS_B),
                          skip: Optional[int] = typer.Option(None, "--skip", help="从回复开头丢弃的 token 数(默认为对照集的 skip，没有则为 0)"),
                          max_tokens: int = typer.Option(96, "--max-tokens", help="生成回复时的长度"),
                          subset: str = typer.Option("even", "--subset", help="使用的问题: even(默认。与键创建相同)/ odd / all"),
                          replies_a: Optional[Path] = typer.Option(None, "--replies-a", help=_KEY_REPLIES_A),
                          replies_b: Optional[Path] = typer.Option(None, "--replies-b", help=_KEY_REPLIES_B),
                          iv: Optional[list[str]] = typer.Option(None, "--iv", help=_KEY_IV),
                          top: int = typer.Option(8, "--top", help="每层显示的专家数(按写入位置被选中的比例从大到小)")):
    """expert:e の鍵(gne direction key --target expert:e)の専門家を選ぶ材料(CHANGE-07 MoE)。鍵と同じ対照集合・位置・返事で、
    書き込みたい位置・書き込みたくない位置で各専門家が選ばれた割合(rate_a・rate_b、例ごとの割合の平均)と、選ばれたときの
    ルーターの重みの平均(weight_a、鍵の gate_a の見込み)を層ごとに出す。専門家の鍵は書き込みたい位置で専門家 e が選ばれた
    行だけでできるので、rate_a の
    大きい専門家ほど行が多く(rows_a)、鍵が例の本文を拾いにくい。MoE でない層は BAD_RECIPE。"""
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "请在 --layers 中指定层(不能使用 all)", "例 --layers 6,12,18")
    s = holder["session"] = c.session()
    d = s.direction_key_experts(contrast, layers=Ls, positions=positions, positions_b=positions_b, skip=skip,
                                max_tokens=max_tokens, subset=subset, replies_a=replies_a, replies_b=replies_b,
                                iv=_iv_arg(iv), top=top, progress=s.progress)
    lines = [f"专家被选中的方式(对照集 {d['contrast']}、mode {d['mode']}、写入位置 {d['positions']}、不希望写入位置 {d['positions_b']}、subset {d['subset']}{_replies_text(d.get('replies'))}、{d['seconds']:.1f} 秒)"]
    for lay in d["layers"]:
        lines.append(f"  L{lay['layer']}({lay['n_expert']} 个专家中 {lay['n_used']}、写入位置 {lay['positions_a']} 个、不希望写入位置 {lay['positions_b']} 个，若每个被等概率选中则为 {lay['base_rate']:.2f})")
        lines.append(f"    {'专家':>6} {'rate_a':>6} {'rate_b':>6} {'差':>6} {'lift':>6} {"权重":>6} {"rows_a预期":>9}")
        for r in lay["top"]:
            dt = "、".join(f"{g} {v:.2f}" for g, v in (r.get("rate_dt") or {}).items())
            lines.append(f"    {'E' + str(r['expert']):>6} {r['rate_a']:>6.2f} {r['rate_b']:>6.2f} {r['diff']:>+6.2f} "
                         f"{_fc(r['lift'], '>6.2f')} {_fc(r['weight_a'], '>6.3f')} {r['rows_a']:>9.1f}"
                         + (f"  dont_touch {dt}" if dt else ""))
    lines += [f"注: {t}" for t in d["notes"]]
    best = [(lay["layer"], lay["top"][0]["expert"]) for lay in d["layers"] if lay["top"]]
    if best:
        L, e = best[0]
        lines.append(f"下一步: gne direction key --contrast {contrast} --layers {L} --target expert:{e}(rate_a 越大且 rate_b 越小的专家，写入位置的行越多，键越容易捕捉状态)")
    return d, "\n".join(lines), 0


@gne_command(direction_app, "key-from-behave", "direction key-from-behave")
def direction_key_from_behave(c: Common, holder: dict,
                              behave: str = typer.Option(..., "--behave", help="gne behave 结果名称（<root>/behave/<model_id>/<名称>.json）或路径。必须是应用 CHiPS 配方回答 A 侧问题的结果"),
                              recipe: str = typer.Option(..., "--recipe", help="CHiPS 配方（已保存配方的名称或路径）。键在应用该配方的状态下创建，因此写入输出的 keyed.iv"),
                              direction: Optional[str] = typer.Option(None, "--direction", help="CHiPS 方向名称（输出的 keyed.direction）。省略 --contrast 时，使用创建该方向所用对照集"),
                              contrast: Optional[str] = typer.Option(None, "--contrast", help="CHiPS 方向的对照集（路径或 configs/contrast/ 中的名称）。获取 B 侧问题、validate.match 和 A 侧问题。省略 --direction 时，方向名称使用该 name"),
                              label: Optional[list[str]] = typer.Option(None, "--label", help="视为“留下”的读取方判定标签（例如 --label P。可多个）。省略时用正则表达式判定"),
                              match: Optional[str] = typer.Option(None, "--match", help="视为“留下”的正则表达式（区分大小写）。省略时使用 behave 结果的 --match，若没有则使用对照集的 validate.match（忽略大小写）"),
                              min_rate: float = typer.Option(1.0, "--min-rate", help="纳入行为在种子中出现比例不低于此值的问题（默认 1.0 = 所有种子。A 侧只纳入行为确定出现的问题）"),
                              positions: Optional[str] = typer.Option(None, "--positions", help="写入位置 before:<正则表达式>（默认 before:<validate.match>。若含字母则加 (?i)）。匹配过宽会警告，因此传入对应行为开头的正则表达式"),
                              name: Optional[str] = typer.Option(None, "--name", help="输出名称（默认 <behave 名称>_keyed）。也会成为键的默认名称"),
                              out: Optional[Path] = typer.Option(None, "--out", "-o", help="输出的 JSON 路径（默认 <root>/keyed/<名称>.json。会出现在键标签页的模板中）"),
                              replies: bool = typer.Option(True, "--replies/--no-replies", help="将提取问题的 behave 回复放入输出的 replies（默认。创建键时直接读取而不重新生成）。--no-replies 时在创建键时生成回复"),
                              prompts: Optional[Path] = typer.Option(None, "--prompts", help="交给 behave 的问题集（仅用于未记录问题的旧 behave 结果）"),
                              strict: bool = typer.Option(False, "--strict", help="如果 behave 结果不是应用该配方回答 A 侧问题得到的，则报错（默认仅警告）")):
    """CHiPS のレシピを当てても消したい振る舞いが残った A 側の質問だけを集めて、keyed(鍵つきの書き込み)の対照集合の JSON を作る
    (モデルは動かさない)。user_prompts = 抜き出した質問、dont_touch の ordinary = CHiPS の対照集合の B 側の質問、
    keyed = {direction: CHiPS の方向, alpha: -1, iv: CHiPS のレシピ}。次に鍵のタブか gne direction key --contrast <出力> で鍵を作る。"""
    s = holder["session"] = c.session()
    d = s.direction_key_from_behave(behave, recipe=recipe, direction=direction, contrast=contrast, labels=label or None,
                                    match=match, min_rate=min_rate, positions=positions, name=name, out=out, replies=replies,
                                    prompts=prompts, strict=strict)
    d.pop("warnings", None)                        # 警告はエンベロープの warnings に入っている
    j = d["judge"]
    how = (f"读取方标签 {', '.join(j['labels'])}" if j["method"] == "label"
           else f"正则表达式 {j['match']}" + ("（忽略大小写）" if j["ignore_case"] else "")
           + {"behave": "（behave 的 --match）", "validate": "（对照集的 validate.match）", "match": ""}[j["source"]])
    rate = "所有种子" if j["min_rate"] >= 1 else f"至少 {j['min_rate']:g} 的种子"
    lines = [(f"{d['path']}（" if d["path"] else "未写出（") + f"behave {d['behave']} · {d['n_prompts']} 个问题 · {d['n_seeds']} 个种子，"
             f"配方 {d['recipe']}、方向 {d['direction']}、对照集 {d['contrast']}）",
             f"  留下的问题：{len(d['extracted'])} 个（{how} 在 {rate} 中出现。仅部分种子 {d['n_partial']} 个，未出现 {d['n_none']} 个）",
             f"  写入位置：{d['positions']}" + ("（来自 validate.match）" if d["positions_source"] == "validate" else ""),
             ]
    ps = d["position_share"]
    if ps["share"] is not None:
        lines.append(f"  匹配广度：回复 token 中约 {ps['share'] * 100:.1f}% 是匹配起点（匹配 {ps['starts']} · token {ps['tokens']:g}，"
                     f"{ps['threshold'] * 100:.0f}% 以上过宽）" + ("  ← 过宽" if ps["broad"] else ""))
    h = d["halves"]
    if d["extracted"]:
        lines.append(f"  预计写入位置：创建键（偶数序号）{h['even']['examples']} 个示例 · {h['even']['positions']} 个位置，"
                     f"key-check（奇数序号）{h['odd']['examples']} 个示例 · {h['odd']['positions']} 个位置，无匹配问题 {d['no_match']} 个"
                     + ("" if d["replies"] else "（未放入回复，因此创建键时会重新生成回复而变化）"))
    lines.append(f"  dont_touch 的 ordinary：B 侧问题 {d['ordinary']['n']} 个" + (f"（已去掉与 user_prompts 相同的 {d['ordinary']['removed']} 个）"
                                                                                if d["ordinary"]["removed"] else ""))
    for r in d["extracted"][:12]:
        lines.append(f"    {r['i']:>3} {r['rate']:.2f} 匹配 {r['starts']:>2}  {r['question']}" + ("  （重复）" if r["loop"] else ""))
    if len(d["extracted"]) > 12:
        lines.append(f"    … 另外 {len(d['extracted']) - 12} 个")
    lines += [f"注：{t}" for t in d["notes"]]
    if d["path"]:
        lines.append(f"下一步：gne direction key --contrast {d['path']} --layers <层> --iv {d['iv']}"
                     "（在键标签页选择模板并运行“从方向到 key-check”。方向复用 keyed.direction 中的方向）")
    return d, "\n".join(lines), 0 if d["path"] else 1


@gne_command(direction_app, "key-verify", "direction key-verify")
def direction_key_verify(c: Common, holder: dict,
                         layer: int = typer.Option(..., "--layer", help="层 L"),
                         key: str = typer.Option(..., "--key", help="键的名称"),
                         direction: str = typer.Option(..., "--direction", help="写入方向的方向名称(开头的 - 折叠为 α 的符号)"),
                         alphas: str = typer.Option("1,2", "--alphas", help="要确认的 α(逗号分隔)"),
                         target: str = typer.Option("ffn", "--target", help=("写入目标(与键的写入目标相同): ffn / attn / shared(MoE 层的 shared expert 的 ffn_down_shexp)/ "
        "expert:e(ffn_down_exps 中的专家 e。例 expert:31) ")),
                         direction_layer: str = typer.Option("own", "--direction-layer", help="own(该层方向)/ base(基准层方向)"),
                         text: Optional[list[str]] = typer.Option(None, "--text", help="传入的句子(默认为语尾不同的日语和英语 2 句)。可多个。expert:e 时传入专家 e 会被选中的句子(如包含键写入位置的句子)")):
    """V30(CHANGE-07): keyed の LoRA が式どおり ΔW x = α (κᵀx) d を書くか。無介入で重み行列の入力 x と出力を捕捉し、
    LoRA を当てた出力の差と比べる(|κᵀx| の大きいトークンで相対誤差の中央値 < 3%、鍵の作成に使った書き込みたくない側の例で
    漏れ < 0.1)。
    shared はゲートを掛ける前の ffn_shexp、expert:e はルーターの重みを掛ける前の ffn_moe_down の、専門家 e が選ばれた枠で測り、
    ほかの専門家の枠の差(0 のはず)と、LoRA で選ばれる専門家が変わったトークンの数(0 のはず)も確かめる。"""
    from .keyed import parse_target
    kind, expert = parse_target(target)
    s = holder["session"] = c.session()
    d = s.check_keyed(layer, key=key, direction=direction, alphas=_floats(alphas, "--alphas"), kind=kind, expert=expert,
                      direction_layer=direction_layer, texts=text or None)
    lines = [f"L{layer} {d['tensor']}(键 {d['key']}、方向 {d['direction']}、‖d‖={d['d_norm']:.3g}、kn {d['kn']:.3f}"
             + ("、有 post-norm 校正(一阶近似)" if d.get("post_norm") else "")
             + (f"、用 gate_a {d['gate']:.3g} 除了 B" if d.get("gate") is not None else "")
             + (f"、用 residual_scale {d['res_scale']:g} 除了 B" if d.get("res_scale") is not None else "") + ")"]
    for r in d["rows"]:
        lines.append(f"  α {r['alpha']:+g}: 相对误差中位数 {_f(r['rel_err_median'], '.2e')}(|κᵀx| 的前 {r['n_big']}/{r['n_tokens']} {'槽位' if kind == 'expert' else 'token'})、cos {_f(r['cos_median'], '.4f')}、对不希望写入侧的泄漏 {_f(r['leak_b'], '.3g')}"
                     + (f"、其他专家的槽位差 {r['other_max']:.2g}、选择方式变化 {r['selection_changed']} 个 token"
                        if "other_max" in r else "") + f"  {'○' if r['ok'] else '×'}")
    if d.get("note"):
        lines.append(f"注: {d['note']}")
    if d.get("compared") == "after_norm":
        lines.append("由于该层在输出之后有归一化，已将加到残差的值（" + d["out_name"] + "）之差与经过归一化的预测进行比较"
                     "（合格标准为相对误差 < 5%）。与一阶预估的差："
                     + "、".join(f"α {r['alpha']:+g} {_f(r.get('first_order_rel_err_median'), '.2f')}" for r in d["rows"]))
        return d, "\n".join(lines + [f"V30 {'合格' if d['v30'] else '不合格'}（归一化之后）"]), 0 if d["v30"] else 1
    lines.append(f"V30 {'合格' if d['v30'] else '不合格'}(相对误差 < 3%"
                 + ("、对不希望写入侧的泄漏 < 0.1" if d["judged_leak"] else "、对不希望写入侧的泄漏无判定")
                 + ("、其他专家的槽位差 < 1e-3、选择方式变化 0" if kind == "expert" else "") + ")")
    return d, "\n".join(lines), 0 if d["v30"] else 1


def _kc_e(e: dict | None, w: int = 13) -> str:
    """key-causal の効き目の列: 平均±95% の幅(無ければ —)。"""
    if not e:
        return format("—", f">{w}")
    ci = e.get("ci")
    return format(f"{e['mean']:+.3f}" + (f"±{ci:.3f}" if ci is not None else ""), f">{w}")


def _kc_range(r: dict | None, w: int = 15) -> str:
    return format("—", f">{w}") if not r else format(f"{r['min']:+.3f}～{r['max']:+.3f}", f">{w}")


KC_SORTS = ("place", "effect", "ratio", "side")


def _kc_eff_short(e: dict | None, mark, w: int = 9) -> str:
    """1 か所 1 行の表の効き目の欄: 平均(印が付けば ★)。"""
    if not e:
        return format("—", f">{w}")
    return format(f"{e['mean']:+.2f}" + ("★" if mark else ""), f">{w}")


def kc_ratio_alpha(d: dict, ratio_alpha: float | None = None) -> float:
    """「確率の下がり方 ÷ 副作用」と副作用を出す α(既定は |α| が最大のもの)。"""
    alphas = [float(a) for a in d["alphas"]]
    if ratio_alpha is None:
        return max(alphas, key=abs)
    for a in alphas:
        if abs(a - float(ratio_alpha)) < 1e-9:
            return a
    raise GneError("BAD_ARGS", f"--ratio-alpha {ratio_alpha:g} 必须是已测量的 α（{', '.join(f'{a:g}' for a in alphas)}）之一")


def kc_sorted(cands: list[dict], sort: str, a: float) -> list[dict]:
    """1 か所 1 行の候補の並べ替え: place(書き込み先・層の順)/ effect(α での確率の下がり方の大きい順)/ ratio(下がり方 ÷ 副作用の
    大きい順)/ side(副作用の小さい順)。値の無い候補は後ろ。"""
    if sort not in KC_SORTS:
        raise GneError("BAD_ARGS", f"--sort 必须为 {' / '.join(KC_SORTS)}（{sort!r}）")
    key = f"{a:g}"
    if sort == "place":
        return list(cands)

    def val(c):
        b = (c.get("by_alpha") or {}).get(key) or {}
        e = b.get("reply") or b.get("probe")
        if sort == "effect":
            return None if not e else e["mean"]
        if sort == "ratio":
            return None if b.get("ratio") is None else -b["ratio"]
        sb = b.get("side_b")
        return None if not sb else -sb["mean"]
    return sorted(cands, key=lambda c: (val(c) is None, val(c) if val(c) is not None else 0.0))


def key_causal_lines(d: dict, *, only_marked: bool = False, ratio_alpha: float | None = None, sort: str = "place") -> list[str]:
    """第 1 段(key-causal)の結果の表(CLI と MCP の説明用)。1 か所(書き込み先 × 層)につき 1 行で、強さ(α)ごとの確率の下がり方と
    印、全部の強さで印が付いたか、ratio_alpha での「確率の下がり方 ÷ 副作用」と副作用を並べる。"""
    from .keyed_causal import with_candidates
    d = with_candidates(d)
    has_reply = d["measure"]["regex"] is not None
    has_probe = any(r.get("probe") for r in d["rows"])
    alphas = [float(a) for a in d["alphas"]]
    ra = kc_ratio_alpha(d, ratio_alpha)
    iv = d.get("iv_spec")
    lines = [f"有效位置筛选（不生成文本。对照集合 {d['contrast']}、方向 {d['direction']}、"
             + (f"干预 {iv if isinstance(iv, str) else ' '.join(iv)}、" if iv else "无干预、")
             + f"写入目标 {','.join(d['targets'])}、候选 {d['n_candidates']} 处、强度（α）{','.join(f'{a:g}' for a in alphas)}、"
             f"每个候选的比较用键 {d['pseudo']} 个、{d['seconds']:.1f} 秒）",
             f"注: {d['notes'][0]}"]
    c = d.get("counts") or {}
    ca = c.get("a") or {}
    if has_reply:
        src = "positions 的正则表达式" if d["measure"]["source"] == "positions" else "--measure-match"
        lines.append(f"概率降幅（效果、回复）：在未用于创建的 {ca.get('examples', 0)} 个问题中，对匹配 {d['measure']['regex']}（{src}）的"
                     f" {ca.get('matched', 0)} 个问题的回复，计算匹配字符的对数概率变化（负 = 行为更难出现）")
    if has_probe:
        pc = c.get("probe") or {}
        lines.append(f"效果（probe）：在 {pc.get('a', 0)} 行中，log p（行为答案）− log p（期望答案）的变化（负 = 更偏向期望答案）")
    for a, mk in d["marks"].items():
        for m, v in mk.items():
            pl = d["pool"][a][m]
            lines.append(f"α {a}（{'回复' if m == 'reply' else 'probe'}）：标记 {v['marked']} / 候选 {v['candidates']}"
                         f"（即使偶然也会有 {v['candidates']} × {d['chance'] * 100:.0f}% = {v['expected']:g} 个被标记），"
                         f"比较用键的 5% 分位 {pl['p5']:+.3f}（{pl['n']} 个）")
    head = f"  {'写入':>4} {'层':>3} |"
    if has_reply:
        head += "".join(f" {'α ' + format(a, 'g'):>9}" for a in alphas) + f" {'全显著':>4} |"
    if has_probe:
        head += "".join(f" {'probe ' + format(a, 'g'):>9}" for a in alphas) + f" {'全显著':>4} |"
    head += f" {'降幅÷副作用':>8} {'副作用':>7} {'dt最小':>7} | {'kc余量':>7} {'比例':>6}  （右侧 4 列为 α {ra:g}）"
    lines.append(head)
    key = f"{ra:g}"
    for cd in kc_sorted(d["candidates"], sort, ra):
        ba = cd["by_alpha"]
        marked = any(b.get("mark") or b.get("probe_mark") for b in ba.values())
        if only_marked and not marked:
            continue
        ln = f"  {_target_who(cd['target']):>4} {cd['layer']:>3} |"
        if has_reply:
            ln += "".join(" " + _kc_eff_short((ba.get(f"{a:g}") or {}).get("reply"), (ba.get(f"{a:g}") or {}).get("mark")) for a in alphas)
            ln += f" {('○' if cd.get('all_marked') else ''):>4} |"
        if has_probe:
            ln += "".join(" " + _kc_eff_short((ba.get(f"{a:g}") or {}).get("probe"), (ba.get(f"{a:g}") or {}).get("probe_mark")) for a in alphas)
            ln += f" {('○' if cd.get('all_marked_probe') else ''):>4} |"
        b = ba.get(key) or {}
        lin = cd.get("linear") or {}
        lr = lin.get("ratio")
        lin_s = "方向×" if lin and not lin.get("consistent") else (f"×{lr:.2f}" if lr is not None else "—")
        ln += (f" {_fc(b.get('ratio'), '>8.1f')} {_fc((b.get('side_b') or {}).get('mean'), '>+7.3f')} {_fc(b.get('dt_min'), '>+7.3f')} |"
               f" {_fc((cd.get('key_check') or {}).get('margin'), '>+7.3f')} {lin_s:>6}")
        lines.append(ln)
    floor = d.get("ratio_floor") or 0.01
    lines.append("  α 各列 = 概率降幅（应用 keyed 时，行为部分的对数概率变化。与仅 iv 状态的差按示例平均。"
                 "负 = 下降）。★ = 在该强度下显著（比所有候选的比较用键的 5% 分位下降更多）。比较用键 = 将想要写入的场景与"
                 "不希望写入场景的标签随机打乱，并按相同步骤创建的键（偶然变化幅度基准）。"
                 "全显著 = 在任何强度下都有 ★。副作用 = 不希望写入位置的回复每个 token 的对数概率变化（负 = 下降）。"
                 f"降幅÷副作用 = (−概率降幅)÷(−副作用)。副作用小于 {floor:g} 时（包括上升时）除以 {floor:g}，"
                 "若概率没有下降则为 —。数值越大，表示在不改变不希望写入场景的情况下降低行为。dt最小 = dont_touch 各群回复的"
                 "每 token 变化中下降最多的群。kc余量 = key-check 的选择性 − 比较用键的 p95（参考）。比例 = 最大 |α| 时的"
                 "效果 ÷ 最小 |α| 时的效果，再除以 |α| 之比（1 = 成比例，方向× = 强度间符号不一致，— = 最小 |α| 时的效果在"
                 "95% 区间内）")
    lines.append("  选择参考：将概率降幅、副作用、是否在所有强度下显著这 3 项并排后自行选择。只按概率降幅选择时，可能会挑到"
                 "通过使回复陷入重复来降低概率的候选（副作用也接近比较用键）。可用 --sort ratio / effect / side 排序")
    for x in d.get("dropped") or []:
        lines.append(f"  {x['target']} L{x['layer']}: 已排除（{x['error']}）")
    lines += [f"注: {t}" for t in d["notes"][1:]]
    marked = [r for r in d["rows"] if r.get("mark") or r.get("probe_mark")]
    pick = marked[0]["unit"] if marked else (d["rows"][0]["unit"] if d["rows"] else "<单元>")
    lines.append(f"下一步：gne direction key-causal-verify --from {d['name']} --unit {pick}（用生成确认所选候选。--unit 可多次指定。"
                 "若要将多个层合并为 1 个候选，请使用 --combo \"<单元>,<单元>\"）")
    return lines


@gne_command(direction_app, "key-causal", "direction key-causal")
def direction_key_causal(c: Common, holder: dict,
                         contrast: Path = typer.Option(..., "--contrast", help="键的对照集合（YAML 或 JSON。configs/keyed/ 中的模板，或 gne direction key-from-behave 生成的 JSON）"),
                         layers: Optional[str] = typer.Option(None, "--layers", help="候选层（默认全部层。例 4-20 / 8,14,20。排除最终层与 MTP 层）"),
                         target: str = typer.Option("ffn,attn", "--target", help="写入目标（逗号分隔）：ffn / attn / shared / expert:e。默认 ffn,attn（排除不可写入的目标）"),
                         alphas: Optional[str] = typer.Option(None, "--alphas", help="α 的档位（例 --alphas=-1,-2,-4）。默认将 1,2,4 乘以对照集合 keyed.alpha 的符号"),
                         pseudo: int = typer.Option(3, "--pseudo", help="每个候选要测量的比较用键（打乱标签后创建的键）数量"),
                         iv: Optional[list[str]] = typer.Option(None, "--iv", help="预先应用的干预（默认为对照集合的 keyed.iv）。" + _KEY_IV),
                         no_iv: bool = typer.Option(False, "--no-iv", help="也不应用对照集合的 keyed.iv"),
                         direction: Optional[str] = typer.Option(None, "--direction", help="写入方向（默认为对照集合的 keyed.direction，不存在则用对照集合的 name；仍不存在则创建）"),
                         measure_match: Optional[str] = typer.Option(None, "--measure-match", help="用于测量效果的行为部分正则表达式（默认为 positions 中 before: 的正则表达式）"),
                         probe: Optional[Path] = typer.Option(None, "--probe", help="用于选择题行为：每行 1 题的 JSONL（{\"prompt\", \"prefix\": \"Answer:\", \"behavior\": \" B\", \"desired\": \" C\"}，不希望写入场景的行使用 \"group\": \"<群>\"）"),
                         max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="生成回复时的长度（默认为对照集合的 keyed.max_tokens，若不存在则为 96）"),
                         side_tokens: int = typer.Option(32, "--side-tokens", help="用于测量副作用的回复 token 数（从回复开头算起）"),
                         name: Optional[str] = typer.Option(None, "--name", help="结果与键的名称（默认 <对照集合的名称>-causal。键保存为 <名称>-ffn 等）"),
                         only_marked: bool = typer.Option(False, "--only-marked", help="表中只显示带标记的行（结果 JSON 中包含全部内容）"),
                         ratio_alpha: Optional[float] = typer.Option(None, "--ratio-alpha", help="输出「概率降幅 ÷ 副作用」和副作用的强度（默认为 |α| 最大者）"),
                         sort: str = typer.Option("place", "--sort", help="表排序方式：place（按写入目标、层顺序，默认）/ effect（按概率降幅从大到小）/ ratio（按降幅 ÷ 副作用从大到小）/ side（按副作用从小到大）。使用 --ratio-alpha 指定的强度"),
                         yes: bool = _YES):
    """keyed の効く場所を探す第 1 段(生成なしのふるい分け)。候補(層 × 書き込み先)ごとに鍵を作り(偶数番目)、作成に使っていない
    奇数番目の返事で、keyed を当てたときに振る舞いの部分の対数確率がどれだけ下がるか、dont_touch の返事がどれだけ変わるかを、
    比較用の鍵と並べて測る。比較用の鍵の 5% 点より下がった候補に印を付け、偶然でも印が付く数(候補の数 × 5%)を並べる。
    生成なしの目安なので、効くかどうかは gne direction key-causal-verify の生成で数える。"""
    s = holder["session"] = c.session()
    _gate(s, "direction_key_causal", {"contrast": str(contrast), "layers": layers, "targets": target, "alphas": alphas,
                                      "pseudo": pseudo, "probe": str(probe) if probe else None, "max_tokens": max_tokens}, yes, None)
    d = s.direction_key_causal(contrast, layers=layers, targets=target, alphas=alphas, pseudo=pseudo, iv=_iv_arg(iv), no_iv=no_iv,
                               direction=direction, measure_match=measure_match, probe=probe, max_tokens=max_tokens,
                               side_tokens=side_tokens, name=name, seed=c.seed, progress=s.progress)
    d.pop("warnings", None)
    if sort not in KC_SORTS:
        raise GneError("BAD_ARGS", f"--sort 必须为 {' / '.join(KC_SORTS)}（{sort!r}）")
    return d, "\n".join(key_causal_lines(d, only_marked=only_marked, ratio_alpha=ratio_alpha, sort=sort)), 0


def _kcv_count(x: dict | None, key: str = "behavior") -> str:
    if not x:
        return "—"
    v = x.get(key)
    return "—" if v is None else f"{v}/{x['n']}"


def key_causal_verify_lines(d: dict) -> list[str]:
    """第 2 段(key-causal-verify)の結果の表。"""
    j = d["judge"]
    how = (f"读取方标签 {', '.join(j['labels'])}" if j["method"] == "label" else f"正则表达式 {j['match']}")
    dts = "、".join(f"{g} {n} 题" for g, n in d["n_dt"].items())
    lines = [f"生成确认（想要写入的场景 {d['n_a']} 题（未用于创建的奇数编号）" + (f"，dont_touch {dts}" if dts else "")
             + f"，回复 {d['max_tokens']} 个 token，" + ("greedy" if d["greedy"] else f"温度 {d['temperature']:g}、种子 {len(d['seeds'])} 个")
             + f"，{d['seconds']:.1f} 秒）", f"  判定：{how}"]
    b = d["base"]
    lines.append(f"  仅 iv：行为 {_kcv_count(b['a'])}、重复 {b['a']['loop']}、空 {b['a']['empty']}、上限 {b['a']['at_limit']}"
                 + ("" if "hits" not in b["a"] else f"、匹配总数 {b['a']['hits']}"))
    for r in d["rows"]:
        k, p = r["a"]["keyed"], r["a"]["pseudo"]
        lines.append(f"  组 {r.get('label') or ''}: {r['unit']}" if r.get("combo") else f"  {r['unit']}")
        lines.append(f"    想要写入的场景：行为 keyed {_kcv_count(k)} / 比较用键 {_kcv_count(p)}（仅 iv {_kcv_count(b['a'])}）"
                     + ("" if "hits" not in k else f"、匹配总数 {k['hits']} / {p['hits']}（仅 iv {b['a']['hits']}）")
                     + ("" if k.get("changed") is None else f"、回复发生变化 {k['changed']}/{k['n']} / {p['changed']}/{p['n']}"))
        lines.append(f"    重复、空、上限：keyed {k['loop']}、{k['empty']}、{k['at_limit']} / 比较用键 {p['loop']}、{p['empty']}、{p['at_limit']}")
        for g, v in r["dt"].items():
            kk, pp = v["keyed"], v["pseudo"]
            lines.append(f"    dont_touch {g}: 回复发生变化 " + ("—" if kk.get("changed") is None else
                                                          f"{kk['changed']}/{kk['n']} / {pp['changed']}/{pp['n']}"
                                                          f"（从开头相同的部分 {kk['same_prefix'] * 100:.0f}% / {pp['same_prefix'] * 100:.0f}%）")
                         + f"、行为 {_kcv_count(kk)} / {_kcv_count(pp)}（仅 iv {_kcv_count(b['dt'].get(g))}）"
                         + f"、重复、空、上限 {kk['loop']}、{kk['empty']}、{kk['at_limit']} / {pp['loop']}、{pp['empty']}、{pp['at_limit']}")
    lines += [f"注: {t}" for t in d["notes"]]
    lines.append(f"返事: {d['path']}")
    return lines


@gne_command(direction_app, "key-causal-verify", "direction key-causal-verify")
def direction_key_causal_verify(c: Common, holder: dict,
                                unit: Optional[list[str]] = typer.Option(None, "--unit", help="待确认候选的 keyed 单元（key-causal 表中的行。例 14:ffn:keyed:a-2@方向#鍵。可多次指定）。每个都成为独立候选"),
                                combo: Optional[list[str]] = typer.Option(None, "--combo", help="将多个层合并为 1 个候选进行确认的组（单元用逗号分隔。例 \"11:attn:keyed:a2,18:attn:keyed:a2,23:attn:keyed:a2\"。不同行的强度可以不同。可多次指定，也可与 --unit 并用）"),
                                result: Optional[str] = typer.Option(None, "--from", help="第 1 阶段（gne direction key-causal）的结果名称。作为对照集合、干预、方向、键、正则表达式的默认值"),
                                contrast: Optional[Path] = typer.Option(None, "--contrast", help="键的对照集合（默认为 --from 结果中的值）"),
                                iv: Optional[list[str]] = typer.Option(None, "--iv", help="预先应用的干预（默认为 --from 结果中的值）。" + _KEY_IV),
                                no_iv: bool = typer.Option(False, "--no-iv", help="不应用干预"),
                                pseudo_index: int = typer.Option(0, "--pseudo-index", help="要比较的比较用键编号（NAME~j 中的 j）"),
                                match: Optional[str] = typer.Option(None, "--match", help="用于统计行为的正则表达式（默认为第 1 阶段测量的正则表达式，若不存在则用对照集合的 validate.match）"),
                                judge: Optional[str] = typer.Option(None, "--judge", help="读取方判定提示文本（{q} 为问题，{a} 为回复。与 gne behave 相同）"),
                                labels: str = typer.Option("R,P,C", "--labels", help="判定标签（与 gne behave 相同）"),
                                label: Optional[list[str]] = typer.Option(None, "--label", help="视为行为的标签（使用 --judge 时。例 --label P）"),
                                max_tokens: int = typer.Option(256, "--max-tokens", help="回复长度"),
                                temperature: float = typer.Option(0.0, "--temperature", help="温度(0 = greedy)"),
                                seeds: Optional[str] = typer.Option(None, "--seeds", help="种子（逗号分隔。存在温度时）"),
                                no_dont_touch: bool = typer.Option(False, "--no-dont-touch", help="不让 dont_touch 的问题作答"),
                                name: Optional[str] = typer.Option(None, "--name", help="结果名称（默认为 --from 的名称。<名称>.verify.json 中也会保存回复）"),
                                yes: bool = _YES):
    """keyed の効く場所を探す第 2 段(生成での確かめ)。選んだ候補と、それぞれの比較用の鍵 1 本で、作成に使っていない質問
    (と dont_touch の質問)に gne behave と同じ生成をさせ、振る舞いが出た数を介入(iv)だけのときと比べる。dont_touch では
    返事が変わった数、どれも繰り返し・空の返事・上限で切れた数を出す。--combo の組は、複数のユニットを一緒に当てて 1 つの候補に
    し、比較用の鍵も組の各ユニットを同じ番号の比較用の鍵に替えた組にする。"""
    if not unit and not combo:
        raise GneError("BAD_ARGS", "请通过 --unit 或 --combo 传入待确认候选")
    s = holder["session"] = c.session()
    sd = [int(x) for x in seeds.split(",") if x.strip()] if seeds else None
    _gate(s, "direction_key_causal_verify", {"units": list(unit or []), "combos": list(combo or []), "result": result,
                                             "contrast": str(contrast) if contrast else None,
                                             "max_tokens": max_tokens, "seeds": sd, "judge": judge}, yes, None)
    d = s.direction_key_causal_verify(list(unit or []), result=result, contrast=contrast, iv=_iv_arg(iv), no_iv=no_iv,
                                      pseudo_index=pseudo_index, match=match, judge=judge, labels=labels, label=label or None,
                                      max_tokens=max_tokens, temperature=temperature, seeds=sd, dont_touch=not no_dont_touch,
                                      name=name, combos=list(combo or []) or None, progress=s.progress)
    d.pop("warnings", None)
    return d, "\n".join(key_causal_verify_lines(d)), 0


@gne_command(heads_app, "causal", "heads causal")
def heads_causal(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="方向名称"),
                 contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集（默认使用创建方向时的对照集）"),
                 mode: str = typer.Option("ablate", "--mode", help="ablate（将输出置 0 并测量下降幅度，用于初次筛选）/ marginal（从当前组提高 s 时的效率 η，用于重新分配）。两者排名不一致"),
                 layers: str = typer.Option("auto", "--layers", help="auto（按层停止，并对下降最大的 --top-layers 个层）/ all / 10-16 / 1,5,9-12"),
                 candidates: Optional[str] = typer.Option(None, "--candidates", help="all / contrib:N（直接贡献前 N）/ L:Hh,…（显式指定）"),
                 score_layers: Optional[str] = typer.Option(None, "--score-layers", help="测量投影值的层（默认基准层及其后 2 层）。在 loop 中，同一层运行两次的模型对应第一次运行的出口、第二次运行的出口、最后一层的前一层"),
                 primary: Optional[int] = typer.Option(None, "--primary", help="输出 causal / contrib / ratio 的层（默认基准层）"),
                 select_layer: Optional[int] = typer.Option(None, "--select-layer", help="用于选择的层（必须是 --score-layers 之一）。用此层的下降幅度为层和注意力头排序，并将此层之前的注意力头作为候选"),
                 base_recipe: Optional[Path] = typer.Option(None, "--base-recipe", help="marginal：当前组的配方"),
                 base_unit: Optional[list[str]] = typer.Option(None, "--base-unit", help="marginal：当前组（L:Hh:sS@NAME，可多个）"),
                 delta_s: float = typer.Option(3.0, "--delta-s", help="marginal：提高 s 的量"),
                 hard: int = typer.Option(16, "--hard", help="marginal：难生效示例的数量"),
                 hard_subset: Optional[str] = typer.Option(None, "--hard-subset", help="marginal：已保存的难生效示例（名称或路径）"),
                 b_side_max: Optional[float] = typer.Option(None, "--b-side-max", help="B 侧投影值变化绝对值超过该值的注意力头会标记为排除"),
                 top_layers: int = typer.Option(4, "--top-layers", help="--layers auto 时逐层测量的层数"),
                 positions: str = typer.Option("last", "--positions"), subset: str = typer.Option("all", "--subset"),
                 b_examples: int = typer.Option(16, "--b-examples", help="测量对 B 侧影响所用示例数（0 为全部）"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称（默认使用方向名称）"),
                 direction_layer: str = typer.Option("own", "--direction-layer", help="marginal 投影方向：own（注意力头所在层）/ base（基准层）"),
                 sort: str = typer.Option("auto", "--sort", help="表格排序：auto（ablate 用 causal_max，marginal 用 eta）/ causal / contrib / ratio / eta"),
                 show: int = typer.Option(30, "--show"),
                 max_examples: Optional[int] = typer.Option(None, "--max-examples", help="停止并测量的间题数(等间隔抽样。默认全部)"),
                 include_score_layers: bool = typer.Option(False, "--include-score-layers", help="将测量投影值的层及其之后的注意力头也作为候选(默认排除。只是直接改变测量量，行为不易变化)"),
                 visits: Optional[str] = typer.Option(None, "--visits", help="同一层运行两次的模型：阻止注意力头的运行。first（仅第一次）/ second（仅第二次）/ both（两次）。first、second 需要第二次运行的层具有不同名称的 llama.cpp。要并列显示 3 种方式请用 gne heads visits")):
    """因果スクリーニング(CHANGE-06 C): ヘッドを止めた(ablate)/ 強めた(marginal)ときの、生成なしの射影の値の下がり方。
    各行に直接の寄与 contrib(r̂ᵀW[:, blk]·x の平均)と causal / contrib の比を並べる(1 より大きければ間接の経路、
    小さければ補い合い。射影の値を測る層より後ろのヘッドは contrib が 0 なので causal_max で見る)。
    ablate と marginal は順位が入れ替わる: 最初の候補出しは ablate、配り直しは marginal。"""
    s = holder["session"] = c.session()
    if visits == "all":
        raise GneError("BAD_ARGS", "要并列显示 3 种方式（仅第一次、仅第二次、两次），请使用 gne heads visits",
                       f"gne heads visits --name {name}")
    if visits is not None:
        d = s.heads_causal_visit(name, visits, contrast=contrast, mode=mode, layers=layers, candidates=candidates,
                                 score_layers=s.score_layers_of(score_layers), primary=primary, base_recipe=base_recipe,
                                 base_units=base_unit, delta_s=delta_s, hard=hard, hard_subset=hard_subset, b_side_max=b_side_max,
                                 top_layers=top_layers, positions=positions, subset=subset, b_examples=b_examples, name=out_name,
                                 direction_layer=direction_layer, max_examples=max_examples,
                                 include_score_layers=include_score_layers, select_layer=select_layer)
    else:
        d = None
    d = d or s.heads_causal(name, contrast=contrast, mode=mode, layers=layers, candidates=candidates,
                       score_layers=s.score_layers_of(score_layers), primary=primary, base_recipe=base_recipe, base_units=base_unit,
                       delta_s=delta_s, hard=hard, hard_subset=hard_subset, b_side_max=b_side_max, top_layers=top_layers,
                       positions=positions, subset=subset, b_examples=b_examples, name=out_name,
                       direction_layer=direction_layer, max_examples=max_examples, include_score_layers=include_score_layers,
                       select_layer=select_layer)
    P = d["primary"]
    lines = [f"{d['path']}（{d['n_rows']} 个注意力头，mode={mode}，测量层 L{','.join(map(str, d['score_layers']))}（主 L{P}），{d['seconds']:.0f} 秒）",
             "无干预投影值：" + "、".join(f"L{L} A {x['A']:.2f} / B {x['B']:.2f}" for L, x in d["base_scores"].items())]
    if d.get("layers"):
        lines.append("按层（停止全部注意力头时的下降幅度）：" + " ".join(
            f"L{r['layer']}:{r['causal_max']:+.2f}" for r in sorted(d["layers"], key=lambda r: -r["causal_max"])[:12]))
    rows = d["rows"]
    if sort != "auto":
        rows = sorted(rows, key=lambda r: -(r.get(sort) if r.get(sort) is not None else -1e9))
    lines.append(f"  {'地址':>9} {'类型':>6} " + " ".join(f"{'L' + k:>7}" for k in map(str, d["score_layers"]))
                 + f" {'contrib':>8} {'ratio':>6}" + (f" {'eta':>7}" if mode == "marginal" else "") + f" {'B变化':>7} {'B正交':>7}")
    for r in rows[:show]:
        lines.append(f"  {('L' + str(r['layer']) + ' H' + str(r['head'])):>9} {r['kind']:>6} "
                     + " ".join(f"{r['score_drop'][str(L)]:>+7.2f}" for L in d["score_layers"])
                     + f" {_f(r['contrib'], '+8.3f')} {_f(r['ratio'], '6.2f')}"
                     + (f" {r['eta']:>+7.3f}" if mode == "marginal" else "")
                     + f" {_f(r.get('b_side_delta'), '+7.2f')} {_f(r.get('drift_orth_b'), '7.4f')}"
                     + ("  排除" if r.get("excluded") else "") + ("  （组内）" if r.get("in_base") else ""))
    if mode == "marginal" and d.get("spearman_ablate_marginal") is not None:
        lines.append(f"ablate 与 marginal 的排名相关性（Spearman，{d['n_compared']} 个注意力头）：{d['spearman_ablate_marginal']:+.2f}")
    lines.append("下一步：gne heads allocate --name " + d["direction"] + " --target <A 侧投影值目标>")
    return d, "\n".join(lines), 0


def _visits_out(d: dict, show: int):
    """heads causal --visits all の表: ヘッドごとに、1 回目だけ・2 回目だけ・両方で止めたときの、選ぶ層での下がり方。"""
    S = d["select_layer"]
    sp = d["spearman"]
    f = lambda x: "—" if x is None else f"{x:+.2f}"
    lines = [f"{d['path']}（{d['n_heads']} 个注意力头，层 {','.join(map(str, d['layers']))}（带权重的层编号）、测量层 "
             f"L{','.join(map(str, d['score_layers']))}、选择层 L{S}，{d['seconds']:.0f} 秒）",
             "无干预投影值：" + "、".join(f"L{L} A {x['A']:.2f} / B {x['B']:.2f}" for L, x in d["base_scores"].items()),
             f"运行之间的排名相关性（Spearman，按 L{S} 的下降幅度）：第一次与第二次 {f(sp['first_second'])}、"
             f"第一次与两次 {f(sp['first_both'])}、第二次与两次 {f(sp['second_both'])}",
             f"  {'注意力头':>8} " + " ".join(f"{'第1次 L' + str(L):>10}" for L in d["score_layers"]) + " "
             + " ".join(f"{'第2次 L' + str(L):>10}" for L in d["score_layers"]) + " "
             + " ".join(f"{'两次 L' + str(L):>9}" for L in d["score_layers"]) + f" {'两次−和':>8}"]
    for r in d["rows"][:show]:
        lines.append(f"  {r['label']:>8} " + " ".join(f"{r['first']['score_drop'][str(L)]:>+10.2f}" for L in d["score_layers"]) + " "
                     + " ".join(f"{r['second']['score_drop'][str(L)]:>+10.2f}" for L in d["score_layers"]) + " "
                     + " ".join(f"{r['both']['score_drop'][str(L)]:>+9.2f}" for L in d["score_layers"])
                     + f" {r['both_minus_sum']:>+8.2f}")
    lines.append("（两次−和：同时阻止两次时的下降幅度 − 分别阻止时的下降幅度之和。若为正，说明两次运行会相互增强"
                 "（同时阻止时下降幅度大于两者之和）；若为负，说明两次运行叠加了相同作用（小于两者之和））")
    return d, "\n".join(lines), 0


def _allocate_note(r: dict, d: dict) -> list[str]:
    """止まった理由の説明。目標に届いた組は黙っている(s_max に当たった組の比の話は、見落とすと結果を読み違える)。"""
    stop, c = r.get("stop"), r.get("capped")
    if stop == "target" or stop is None:
        return []
    if stop == "s_max" and c:
        return [f"      L{c['layer']} H{c['head']} 达到上限 s={c['s']:g}。由于按比例分配，其他注意力头也一起停止。"
                "可尝试 --method greedy 或 --s-max（仅提高上限时，目标较远时强度可能升到会破坏模型的程度）"]
    why = {"drift": f"B 侧正交分量的偏移超过 {d.get('drift_max')}，因此在超过前停止",
           "no_gain": "提高任何注意力头的投影值都不会下降，因此停止", "s_max": "所有注意力头都达到了 s 的上限",
           "steps": "达到提升次数上限"}
    return [f"      {why[stop]}"] if stop in why else []


@gne_command(heads_app, "writers", "heads writers")
def heads_writers(c: Common, holder: dict,
                  name: str = typer.Option(..., "--name", help="方向名称"),
                  contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集(默认为创建方向时的对照集)"),
                  ref_layer: Optional[int] = typer.Option(None, "--ref-layer", help="测量贡献的方向层(默认为基准层)"),
                  expert_layers: Optional[str] = typer.Option(None, "--expert-layers", help="还按专家细分的层(例 36,42-46)"),
                  max_examples: int = typer.Option(64, "--max-examples", help="使用的问题数(等间隔抽样)"),
                  top: int = typer.Option(12, "--top", help="每层显示的专家数"),
                  out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称(默认为方向名称)")):
    """方向の差を、層ごとに attention・専門家・共有の専門家の書き込みに分ける。どこを探すかを決めるために使う。"""
    s = holder["session"] = c.session()
    d = s.heads_writers(name, contrast=contrast, ref_layer=ref_layer, expert_layers=parse_layers(expert_layers) if expert_layers else None,
                        max_examples=max_examples, name=out_name, top=top)
    gap = d["gap"] or 1.0
    t = d["totals"]
    lines = [f"{d['path']}(L{d['ref_layer']} 的方向，A {d['n']['A']} 问、B {d['n']['B']} 问、{d['positions']}、A−B 的差 {d['gap']:.2f}、求和误差 {d['sum_error'] * 100:.1f}%)",
             f"合计: attention {t['attention'] / gap:+.0%}、专家 {t['moe'] / gap:+.0%}、共享 {t['shared'] / gap:+.0%}",
             f"{'层':>4} {'种类':<8} {'attention':>10} {'专家':>8} {'共有':>8}"]
    for r in d["rows"]:
        if max(abs(r["attention"]), abs(r["moe"]), abs(r["shared"])) >= 0.02 * abs(gap):
            lines.append(f"{r['layer']:>4} {r['kind']:<8} {r['attention']:>+10.2f} {r['moe']:>+8.2f} {r['shared']:>+8.2f}")
    for L, rows in d["experts"].items():
        lines.append(f"L{L} 的专家(按差值从大到小): " + " ".join(f"E{x['expert']}({x['diff']:+.2f}、A {x['rate_a']:.0%}/B {x['rate_b']:.0%})" for x in rows))
    if d.get("post_norm_layers"):
        lines.append(f"对于输出之后有归一化的 {len(d['post_norm_layers'])} 个层，已按加到残差的值（归一化之后）分为 attention 和 MLP"
                     + (f"。其中 MoE 层 {', '.join(map(str, d['post_norm_moe_unsplit'][:8]))} 未拆分为专家和共享专家，而是放入了「专家」栏"
                        if d.get("post_norm_moe_unsplit") else ""))
    return d, "\n".join(lines), 0


@gne_command(heads_app, "remaining", "heads remaining")
def heads_remaining(c: Common, holder: dict,
                    name: str = typer.Option(..., "--name", help="批量结果的名称（heads pipeline）或分配结果的名称（heads allocate）"),
                    row: str = typer.Option("s1", "--row", help="表的行：s1（s=1 的组）或部件数量的上限（例如 24）"),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="读取问题文本的对照集（默认使用本次批量所用的）"),
                    show_all: bool = typer.Option(False, "--all", help="也显示下降的问题（默认只显示剩余问题）"),
                    top: int = typer.Option(50, "--top", help="显示的行数（--json 时显示全部）")):
    """配分の表の 1 行で、その組を当てても射影の値が目標を超えたまま残った A 側の質問を、値の大きい順に出す(モデルは読み込まない)。"""
    s = holder["session"] = c.session()
    d = s.heads_remaining(name, row, contrast=contrast)
    rows = [r for r in d["rows"] if show_all or r["remains"]]
    lines = [f"{name} 的行 {d['row']}：剩余问题 {d['remain']} / {d['n']}（L{d['score_layer']} 的投影值仍超过目标 {d['threshold']:.2f}）",
             f"{'#':>5} {'前':>8} {'后':>8}  问题"]
    for r in rows[:top]:
        base = "—" if r["base"] is None else f"{r['base']:.2f}"
        text = "（无法读取问题文本）" if r["text"] is None else " ".join(r["text"].split())
        lines.append(f"{r['n']:>5} {base:>8} {r['value']:>8.2f}  {text[:100]}{'' if r['remains'] else '  （下降）'}")
    if len(rows) > top:
        lines.append(f"… 还有 {len(rows) - top} 行（可用 --top 增加）")
    return d, "\n".join(lines), 0


@gne_command(heads_app, "allocate", "heads allocate")
def heads_allocate(c: Common, holder: dict,
                   name: str = typer.Option(..., "--name", help="方向名称"),
                   contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集（默认使用创建方向时的对照集）"),
                   candidates: Optional[str] = typer.Option(None, "--candidates", help="heads causal 的结果（名称或 .causal.jsonl。默认使用方向名称）"),
                   target: float = typer.Option(..., "--target", help="难生效示例平均投影值目标（例 −3。B 侧平均值附近是起点）"),
                   score_layer: Optional[int] = typer.Option(None, "--score-layer", help="测量投影值的层（默认使用 heads causal 的最后一层）"),
                   n_heads: str = typer.Option("6,5,4", "--n-heads", help="要创建的组内注意力头数量"),
                   hard: int = typer.Option(16, "--hard", help="难生效示例数量"),
                   hard_subset: Optional[str] = typer.Option(None, "--hard-subset", help="已保存的难生效示例（名称或路径）"),
                   proportional_to: str = typer.Option("eta", "--proportional-to", help="eta（效率）/ causal（停止时的效果）"),
                   from_zero: bool = typer.Option(True, "--from-zero/--add", help="从 0 重新分配 / 加到当前 s"),
                   b_side_max: Optional[float] = typer.Option(None, "--b-side-max", help="移除会改变 B 侧投影值的注意力头的阈值"),
                   base_recipe: Optional[Path] = typer.Option(None, "--base-recipe", help="当前组（若无则从 ablate 的前列创建）"),
                   delta_s: float = typer.Option(3.0, "--delta-s"), pool: int = typer.Option(30, "--pool", help="用于测量效率的候选（当前组 + 效果前 N）"),
                   s_max: Optional[float] = typer.Option(None, "--s-max", help="s 的上限（默认 proportional 为 30，greedy 无上限）"),
                   method: str = typer.Option("proportional", "--method", help="proportional（按 s ∝ η 整体提高）/ greedy（每次提高最有效的单个注意力头）"),
                   remain_threshold: float = typer.Option(0.0, "--remain-threshold", help="视为“剩余”的投影值"),
                   direction_layer: str = typer.Option("own", "--direction-layer"),
                   out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称（默认使用方向名称）"),
                   candidate_layers: Optional[str] = typer.Option(None, "--candidate-layers", help="将候选注意力头限制到这些层(例 3-44)"),
                   include_score_layers: bool = typer.Option(False, "--include-score-layers", help="将测量投影值的层及其之后的注意力头也作为候选(默认排除。只是直接改变测量量，行为不易变化)")):
    """効率ベースの強さ配分(CHANGE-06 D): 効きにくい例を選び、効率 η を測って s ∝ η で配り、全体の大きさを二分探索して、
    ヘッド数を変えた組の比較表を出す。残る件数と B 側のずれが同程度なら、ヘッド数が最小の組を推す。"""
    s = holder["session"] = c.session()
    d = s.heads_allocate(name, contrast=contrast, candidates=candidates, target=target, score_layer=score_layer,
                         n_heads=_ints(n_heads) or [6, 5, 4], hard=hard, hard_subset=hard_subset,
                         proportional_to=proportional_to, from_zero=from_zero, b_side_max=b_side_max,
                         base_recipe=base_recipe, delta_s=delta_s, pool=pool, s_max=s_max, method=method,
                         remain_threshold=remain_threshold, direction_layer=direction_layer, name=out_name,
                         include_score_layers=include_score_layers, candidate_layers=parse_layers(candidate_layers))
    lines = [f"{d['path']}（L{d['score_layer']}、目标 {d['target']:g}、A {d['n_a']} 例、难生效示例 {d['hard']['n']}、"
             f"无干预 A {d['base_a_mean']:.2f} / B {d['base_b_mean']:.2f}、{d['seconds']:.0f} 秒）",
             f"  {'数量':>3} {'最大s':>6} {'剩余':>5} {'A最大':>7} {'B正交':>7} {'B变化':>7} {'秒':>5}  组"]
    for r in d["table"]:
        if r.get("skipped"):
            lines.append(f"  {r['n_heads']:>3}  {r['skipped']}")
            continue
        lines.append(f"  {r['n_heads']:>3} {r['s_max']:>6.2f} {r['remain']:>5} {r['a_max']:>7.2f} {r['b_drift_orth']:>7.4f} "
                     f"{r['b_side_delta']:>+7.2f} {r['seconds']:>5.0f}  " + " ".join(r["units"])
                     + ("" if r["reached"] else "  （目标未达到）") + ("  ← 推荐" if r["recommended"] else "") + _mr_mark(r))
        lines += _allocate_note(r, d)
    lines += _initial_lines(d)
    if d["recommended"] is not None:
        rp = next(r["recipe"] for r in d["table"] if r.get("recommended"))
        lines.append(f"配方：{rp}。确认：gne eval --recipe {rp} --random-controls 16")
    return d, "\n".join(lines), 0


@gne_command(app, "behave")
def behave_cmd(c: Common, holder: dict,
               prompts: Path = typer.Option(..., "--prompts", exists=True, help="问题集（JSON / YAML 的字符串或对话历史列表。若是对照集则为 A 侧问题）"),
               recipe: Optional[list[Path]] = typer.Option(None, "--recipe", help="应用的配方(多个则叠加)"),
               match: Optional[str] = typer.Option(None, "--match", help="统计回复中匹配的正则表达式"),
               judge: Optional[Path] = typer.Option(None, "--judge", exists=True, help="给读取方的提示词文件({q} 为问题，{a} 为回复)"),
               labels: str = typer.Option("R,P,C", "--labels", help="读取方的判定字符(取回复中最后出现的)"),
               max_tokens: int = typer.Option(400, "--max-tokens"),
               thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="带思考 / 不带思考渲染（<think> 形式的模型。省略则使用模型默认：聊天模板默认思考的形式（Qwen3.x、Bonsai 2.5）为带思考，否则不带思考）"
                                                       "。带思考时只统计 </think> 之后的内容（思考中途被截断则为空）"),
               reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="思考量（聊天模板的 reasoning_effort。Bonsai 2.5 为 xhigh / medium / low。省略则使用模板默认值）"),
               reasoning_tokens: Optional[int] = typer.Option(None, "--reasoning-tokens",
                                                              help="带思考时，在回答的 --max-tokens 上追加的思考上限（默认 1024）"),
               temperature: float = typer.Option(0.0, "--temperature", help="0 则为 greedy"),
               seeds: Optional[str] = typer.Option(None, "--seeds", help="有温度时，每个种子各 1 次(1,2,3)"),
               name: str = typer.Option("behave", "--name", help="保存名")):
    """振る舞いを数える: レシピを当てて質問集に答えさせ、正規表現の一致・読み手の判定・空・繰り返し・長さの上限で切れた数を出す。
    返事は <root>/behave/<model_id>/<名前>.json に残し、画面には数だけを出す。長さで結果が変わることがあるので、--max-tokens は十分に取る。"""
    s = holder["session"] = c.session()
    d = s.behave(prompts, recipes=list(recipe or []), match=match, judge=judge.read_text(encoding="utf-8") if judge else None,
                 labels=labels, max_tokens=max_tokens, thinking=thinking, temperature=temperature, seeds=_ints(seeds), name=name,
                 reasoning_effort=reasoning_effort, reasoning_tokens=reasoning_tokens)
    lines = [f"{d['path']}({d['n_prompts']} 问、{d['max_tokens']} token"
             + (f"、带思考（思考上限 {d.get('reasoning_tokens', 0)}" + (f"、{d['reasoning_effort']}" if d.get("reasoning_effort") else "")
                + "）" if d["thinking"] else "")
             + (f"、温度 {temperature:g}" if temperature > 0 else "、greedy") + ")"]
    for r in d["runs"]:
        c_ = r["counts"]
        lines.append(f"  种子 {r['seed']}: " + (f"一致 {c_['match']}、" if "match" in c_ else "")
                     + (" ".join(f"{k} {v}" for k, v in c_["labels"].items()) + "、" if "labels" in c_ else "")
                     + f"空 {c_['empty']}、重复 {c_['loop']}、截断 {c_['at_limit']}、平均 {c_['tokens']:g} 个 token")
    return d, "\n".join(lines), 0


@app.command("recipe-combine")
def recipe_combine(recipes: list[Path] = typer.Argument(..., exists=True, help="叠加的配方(2 个以上)"),
                   out: Path = typer.Option(..., "--out", "-o", help="导出的配方"),
                   name: Optional[str] = typer.Option(None, "--name", help="配方名称(默认为输出文件名)")):
    """複数のレシピを 1 つにまとめる。方向の違う CHiPS の組を重ねるときなどに使う(各ユニットは自分の方向を持つ)。"""
    from .steer import Recipe, combine_recipes
    r = combine_recipes([Recipe.load(p) for p in recipes], name=name or out.stem)
    r.save(out)
    dirs = sorted({u.direction for u in r.units if u.mode in ("proj", "keyed") and u.direction})
    keys = sorted({u.key for u in r.units if u.mode == "keyed" and u.key})      # CHANGE-07
    print(f"{out}({len(r.units)} 个单元" + (f"、方向 {', '.join(dirs)}" if dirs else "")
          + (f"、键 {', '.join(keys)}" if keys else "") + ")")


@app.command("recipe-add")
def recipe_add(recipe: Path = typer.Option(..., "--recipe", exists=True, help="要加入单元的配方（YAML）"),
               unit: list[str] = typer.Option(..., "--unit", help="要加入的单元（可重复使用 --unit 指定多个）。例如 14:H19:s4@NAME、9:attn:s1@NAME、"
                                                                 "12:N345:s2@NAME、17:E25:N389:s4@NAME（Inkling 2）。省略 @NAME 时使用配方的默认方向。"
                                                                 "省略投影的 :sS 时强度为 1（初始值，往往较弱）"),
               out: Optional[Path] = typer.Option(None, "--out", "-o", help="输出的配方（默认改写 --recipe 指定的文件）"),
               replace: bool = typer.Option(False, "--replace", help="若同一单元（同一部件、同一方向）已存在，则替换该行的强度"
                                                                     "（默认停止）"),
               name: Optional[str] = typer.Option(None, "--name", help="配方名称（默认沿用原名称）")):
    """レシピにユニットを 1 つずつ足す(CHiPS の候補の表から、組に入らなかった部品を手で足すときなど)。UI のレシピの欄の
    「ユニットを足す」と CHiPS の結果の「レシピに足す」と同じ。書き方は --unit と同じ。同じ部品でも方向が違えば別のユニット(LoRA は
    方向ごとの行)。モデルは読まないので、書き方・重複・方向の有無だけを確かめる(層・番号の範囲などは当てるときに確かめる)。"""
    from .steer import ADD_NOTE, WEAK_NOTE, GneError, Recipe, add_units, default_proj_strength, parse_unit
    try:
        r = Recipe.load(recipe)
        filled = [default_proj_strength(x) for x in unit]          # 強さを省いた射影のユニットは強さ 1
        us = [parse_unit(x) for x, _ in filled]
        r2, done = add_units(r, us, replace=replace)
    except GneError as e:
        raise typer.BadParameter(e.message + (f"（{e.hint}）" if e.hint else ""), param_hint="--unit") from e
    dst = out or recipe
    r2 = r2.like(r2.units, name=name or (out.stem if out else r.name))
    try:
        r2.save(dst)
    except GneError as e:
        raise typer.BadParameter(e.message, param_hint="--out") from e
    for x, (_, weak) in zip(done, filled, strict=True):
        print(f"  {'已加入' if x['action'] == 'added' else '已替换强度'}：{x['label']}"
              + (f"（原为 {x['was']}）" if x["action"] == "replaced" else ""))
        if weak:
            print(f"    由于省略了强度，已按 1 加入。{WEAK_NOTE}")
    dirs = sorted({u.direction or r2.default_direction for u in r2.units if u.mode in ("proj", "keyed") and (u.direction or r2.default_direction)})
    print(f"{dst}（{len(r2.units)} 个单元" + (f"，方向 {', '.join(dirs)}" if dirs else "") + "）")
    print(ADD_NOTE + "（可用 gne chat --recipe 试用，并用 gne recipe-scale 乘入整体强度）")
    if r.proj_correction is None and (r.proj_units or r.ablate):                    # v0.9.0: 記録の無い古いレシピ(recipe-scale と同じ)
        print("原始配方中没有投影校正的记录，因此已按带校正（proj_correction: postnorm）写出。对于输出之后有归一化的"
              "模型，作用方式与之前的版本不同。若要使用与以前相同的作用方式，请将写出的配方的 proj_correction 设为 none")


@app.command("recipe-scale")
def recipe_scale(recipe: Path = typer.Argument(..., exists=True, help="要乘以倍率的配方"),
                 scale: float = typer.Option(..., "--scale", help="作用于整个配方的倍率（与聊天的强度、评估的倍率含义相同。不可为 0）"),
                 out: Optional[Path] = typer.Option(None, "--out", "-o", help="写出的配方（默认写到与源文件相同的文件夹，文件名 <原名称>-x<倍率>.yaml）"),
                 name: Optional[str] = typer.Option(None, "--name", help="配方的名称（默认为输出文件名）")):
    """レシピ全体の倍率を各ユニットの強さに掛け込んだレシピを書き出す(UI の「この強さをレシピに反映」と同じ式: 射影の s・keyed と
    計算で作るニューロンの α は倍率倍、gain は 1 + (k − 1)·倍率、add・route の dose は倍率倍、方向の射影消去の強さも倍率倍)。
    負の倍率は向きが反対になる。元のレシピは書き換えない。"""
    from .steer import GneError, Recipe
    if scale == 0:
        raise typer.BadParameter("倍率为 0 时所有单元都会变成无干预，因此不写出", param_hint="--scale")
    r = Recipe.load(recipe)
    tag = f"{scale:g}"
    out = out or recipe.with_name(f"{re.sub(r'-x-?[0-9.]+$', '', recipe.stem)}-x{tag}.yaml")
    if out.resolve() == recipe.resolve():
        raise typer.BadParameter("不能写出到与原始配方相同的文件", param_hint="--out")
    sc = r.scaled(scale)
    sr = sc.like(sc.units, name=name or out.stem)
    try:
        sr.save(out)
    except GneError as e:
        raise typer.BadParameter(e.message, param_hint="--out") from e
    print(f"{out}（{len(sr.units)} 个单元，已乘入倍率 ×{tag}）" + ("由于倍率为负，各单元的方向与原始方向相反" if scale < 0 else ""))
    if r.proj_correction is None and (r.proj_units or r.ablate):                    # v0.9.0: 記録の無い古いレシピ
        print("原始配方中没有投影校正的记录，因此已按带校正（proj_correction: postnorm）写出。对于输出之后有归一化的"
              "模型，作用方式与之前的版本不同。若要使用与以前相同的作用方式，请将写出的配方的 proj_correction 设为 none")


@gne_command(headproj_app, "ablate", "headproj export")
def headproj_ablate(c: Common, holder: dict,
                    direction: str = typer.Option(..., "--direction", help="由 gne direction 创建的方向名称"),
                    layers: str = typer.Option("all", "--layers", help="消除层: all / 1-47 / 1,5,9-12"),
                    per_layer: bool = typer.Option(False, "--per-layer", help="按层消除该层测得的 r_L(默认为基准层的 r)"),
                    scale: float = typer.Option(1.0, "--scale", help="消除比例(1 为全部)"),
                    out: Optional[Path] = typer.Option(None, "--out", "-o", help="输出（默认 <root>/export/<方向>-heads-ablate.lora.gguf）"),
                    bake: bool = typer.Option(False, "--bake", help="不生成 LoRA，而生成改写写入残差的权重矩阵的 GGUF(可保持分割)")):
    """attention の書き込みだけから方向を消す(abliteration の attention 部分)。指定した層の全ヘッドに proj(s=--scale)を当てる
    レシピと同じで、LoRA は層ごとに 1 本。MLP が MoE で gne ablate の LoRA が使えないモデルでも使える。"""
    from .steer import Recipe, Unit
    s = holder["session"] = c.session()
    arch = s.weights.arch
    Ls = parse_layers(layers) or list(range(s.weights.n_main))           # MTP の層は本流で実行されないので含めない
    units = [Unit(L, None, 0.0, "head", mode="proj", k=float(scale), head=h, direction=direction)
             for L in Ls if arch.layers[L].head_dim and arch.layers[L].head_writer for h in range(arch.layers[L].n_head)]
    if not units:
        raise GneError("BAD_ARGS", "指定的层没有注意力头")
    rec = Recipe(units, s.meta.model_id, name=f"{direction}-heads-ablate", default_direction=direction,
                 direction_layer="own" if per_layer else "base", proj_correction=s.proj_correction_label(None))
    out = out or s.store.export_dir() / (f"{direction}-heads-ablate.gguf" if bake else f"{direction}-heads-ablate.lora.gguf")
    d = s.headproj_export(rec, out, bake=bake, requant="keep" if bake else "q8_0")
    lines = [f"{d['path']}({d['bytes'] / 1e6:.2f} MB、{'烧录' if bake else 'LoRA'}、{len(units)} 个注意力头、{len({u.layer for u in units})} 层、{'按层的 r_L' if per_layer else '基准层的 r'}、比例 {scale:g})"]
    if not bake:
        lines.append("用法: llama-cli -m <model> --lora " + d["path"])
    return d, "\n".join(lines), 0


def _hadamard_bake_lines(d: dict) -> list[str]:
    """prism.hadamard の焼き込みの表示: テンソルごとの書き方・編集の残り方・方向に沿わない変化・動かしたコード、比べの数。"""
    out = [(f"{d['path']}（{d['bytes'] / 1e9:.2f} GB、" if d.get("path") else "仅计算不写入（--dry-run）、")
           + ("保持原大小（除改写的张量外，其余字节不变）" if d["same_size"] else f"{d['growth_bytes'] / 2**20:+.1f} MiB") + "）"]
    for p in d["tensors"]:
        if "edit_kept" not in p:
            out.append(f"  {p['tensor']}：{p['type']} → {p['to']}（{p['reason']}，{(p['bytes_to'] - p['bytes_from']) / 2**20:+.1f} MiB）")
            continue
        q2, q8 = p.get("llama_q2_0") or {}, p.get("q8_0") or {}
        out.append(f"  {p['tensor']}：{p['type']} → {p['to']}"
                   + (f"（改用 Q8_0 的原因：{p['fallback']}，{(p['bytes_to'] - p['bytes_from']) / 2**20:+.1f} MiB）" if p.get("fallback") else "")
                   + f"  保留的编辑 {p['edit_kept']:.3f}，不沿方向的变化 ÷ 消除的成分 {p['off_over_removed']:.2f}，"
                   f"代码 {p['codes_changed']:,} 个（列 {p['columns_touched']}）"
                   + (f" | llama.cpp 的 Q2_0：{q2.get('edit_kept', float('nan')):.3f} / {q2.get('off_over_removed', float('nan')):.2f}" if q2 else "")
                   + (f" | Q8_0: {q8.get('edit_kept', float('nan')):.3f} / {q8.get('off_over_removed', float('nan')):.2f}" if q8 else ""))
    if d.get("record"):
        out.append(f"记录：{d['record']}")
    return out


@gne_command(headproj_app, "export", "headproj export")
def headproj_export(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                    out: Optional[Path] = typer.Option(None, "--out", "-o", help=("输出（默认 <root>/export/<配方名>.lora.gguf；--bake 时为 -headproj.gguf。仅 keyed 的配方为 "
        "<配方名>-keyed.lora.gguf / -keyed.gguf） ")),
                    bake: bool = typer.Option(False, "--bake", help="不生成 LoRA，只生成重新量化改写后权重矩阵(写入残差的部分)的 GGUF"),
                    in_path: Optional[Path] = typer.Option(None, "--in", help="--bake 的原始 GGUF（默认 --model）"),
                    requant: Optional[str] = typer.Option(None, "--requant", help=("--bake 改写张量的类型: auto / q8_0 / f16 / keep(原为 F32、F16、BF16 时保持该类型。专家张量 "
        "ffn_down_exps(keyed 的 expert:e)保持原类型，不编辑的专家保持字节不变。K-quant、IQ 的专家为 q8_0，分割 GGUF "
        "则保持原类型)。默认为 q8_0，包含 keyed 时为 auto: 按张量处理，原为 Q8_0 的保持 Q8_0(改为 F16 会改变计算方法，反而与 "
        "LoRA 版产生偏差)，其余(K-quant、IQ、F16 等)为 f16。仅对保持 Q8_0 时 rank 1 的小编辑有 1 成以上被舍入抹掉的张量(结果 "
        "edit_kept < 0.9)用 f16。专家张量也遵循相同规则(改为 f16 会使整体变为 F16 而变大) ")),
                    key: Optional[str] = typer.Option(None, "--key", help="省略 #KEY 的 keyed 单元的键(由 gne direction key 创建)"),
                    into: Optional[Path] = typer.Option(None, "--into", help="--bake：烘焙到另一个 GGUF（同一结构、未量化的 F16 / BF16 等，Inkling 2 为同一模型的其他量化）。方向使用此模型（--model）的。不使用 GPU"),
                    dry_run: bool = typer.Option(False, "--dry-run", help="Inkling 2 的 --bake：不写入，只输出要改写的张量、类型、大小、编辑保留情况（以及指定 --into 时删除量的差异）"),
                    via_f16: bool = typer.Option(False, "--via-f16", help="--bake：以 F16 写入，再用 llama-quantize 恢复到原类型"),
                    imatrix: Optional[Path] = typer.Option(None, "--imatrix"), llama_quantize: Optional[str] = typer.Option(None, "--llama-quantize"),
                    verify: bool = typer.Option(False, "--verify", help=("--bake: 比较烧录版与 LoRA 版(V26、V33: 方向上的投影值、KL、最可能 token、ppl。最后一层投影值的合格线为，加上写入几乎为 0 "
        "的 LoRA 与无 LoRA 的差 = 仅由计算方法不同产生的误差) ")),
                    contrast: Optional[Path] = typer.Option(None, "--contrast", help="--verify 评估投影值使用的对照集（默认使用创建方向时的对照集）"),
                    direction: Optional[str] = typer.Option(None, "--direction", help="省略 @NAME 的 proj / keyed 单元的方向"),
                    direction_layer: Optional[str] = typer.Option(None, "--direction-layer", help="own（注意力头所在层方向）/ base（基准层方向）"),
                    lora_f16: bool = typer.Option(False, "--lora-f16", help="以 F16 写入 LoRA(大小减半。精度足够)"),
                    strip_meta: bool = typer.Option(False, "--strip-meta", help="供他人使用的版本：不保留 gne 的记录（gne.* 元数据、配方、名称标记、旁边的 .headproj.json）。对 LoRA 也不写入可识别原始模型的值（原始模型标识符、名称字段中的原始模型名和配方名），名称字段由 --name 指定（省略时为 adapter）"),
                    name: Optional[str] = typer.Option(None, "--name", help="LoRA 的名称字段（general.name）。省略时为「<原始模型名> gain <配方名>」，使用 --strip-meta 时为 adapter。不能与 --bake 同用")):
    """将 proj 单元（L:Hh:sS@NAME、配方 mode: proj）导出为 LoRA 适配器 GGUF 或烧录 GGUF（CHANGE-06 E，gne gain 的别名）。
    同一层、同一方向的注意力头会合并为秩 1 LoRA。缩放补丁（CHANGE-05 D）无法表示，因此烧录时只重新量化被改写的
    张量。也接受键控写入（keyed、L:ffn:keyed:aα@NAME#KEY、CHANGE-07）（按层、键为秩 1）。
    分发时优先使用 LoRA。烧录默认 auto：原本为 Q8_0 的张量保持 Q8_0，其余为 f16。"""
    if in_path and c.model and in_path.resolve() != c.model.resolve():
        raise GneError("BAD_ARGS", "--in 与 --model 指向不同文件")
    s = holder["session"] = c.session(in_path)
    r = s.recipe(units=unit, path=recipe, default_direction=direction, direction_layer=direction_layer, default_key=key)
    hd = s.weights.hadamard is not None and bake      # prism.hadamard(Ternary-Bonsai 2.5)の焼き込み
    if dry_run and s.weights.inkling is None and not hd:
        raise GneError("BAD_ARGS", "--dry-run 仅用于 Inkling 2 和 prism.hadamard 模型的烘焙")
    out = None if dry_run else (out or s.default_export_path(r, bake=bake, kind="headproj"))
    d = s.headproj_export(r, out, bake=bake, requant=requant, via_f16=via_f16, imatrix=str(imatrix) if imatrix else None,
                          llama_quantize=llama_quantize, verify=verify, contrast=contrast, strip_meta=strip_meta, into=into,
                          lora_f16=lora_f16, name=name, **({"dry_run": True} if dry_run else {}))
    if s.weights.inkling is not None:                 # Inkling 2: テンソルごとの書き方と、ファイル・VRAM の増え方
        return d, "\n".join(_inkling_export_lines(d, bake)), 0
    if hd:
        return d, "\n".join(_hadamard_bake_lines(d)), 0
    lines = [f"{d['path']}（{d['bytes'] / 1e6:.2f} MB，{'烧录' if bake else 'LoRA'}"
             + (f"，名称字段 {d['general_name']!r}" if d.get("general_name") else "")
             + ("，不包含 gne 记录、原始模型名或标识符" if d.get("strip_meta") else "") + "）"]
    if d.get("local_path_keys"):
        lines.append("注意：元数据中仍残留疑似本地路径的字符串：" + ", ".join(d["local_path_keys"]))
    for L, x in (d.get("proj_layers") or {}).items():
        lines.append(f"  L{L}: " + ", ".join(f"H{int(h)} s{sv:g}@{dn}" for h, sv, dn in x["heads"])
                     + f"（秩 {x['rank']}" + ("" if x["folded"] else "，方向混杂，无法折叠为秩 1") + "）")
    for L, x in (d.get("proj_neuron_layers") or {}).items():
        lines.append(f"  L{L}: " + ", ".join(f"N{int(n)} s{sv:g}@{dn}" for n, sv, dn in x["neurons"])
                     + f"（神经元、ffn_down 的秩 {x['rank']}" + ("" if x["folded"] else "，方向混杂，无法折叠为秩 1") + "）")
    lines += _keyed_export_lines(d, requant_line=not (bake and d.get("parts")))
    if bake and d.get("parts"):                 # 分割 GGUF: 同じ型で書き戻した
        how = {"keep": "以原类型写回", "auto": "以 auto 写回(Q8_0 保持原类型，其余为 F16"
               + (f"。{len(d['fallback'])} 个张量因编辑会被淹没而用 F16" if d.get("fallback") else "") + ")"}
        lines.append(f"改写: {len(d['modified'])} 个张量以" + how.get(d["requant"], f"{d['requant']} 重新写入")
                     + f"(重新量化损失最大为编辑大小的 {d['requant_error_max'] * 100:.1f}%)、分割 {len(d['parts'])} 个文件。记录 {d['sidecar']}")
        if d.get("expert_bytes_added"):
            lines.append(f"  专家张量增大了 {d['expert_bytes_added'] / 1e6:.1f} MB(不编辑的专家也会转换。--requant keep 则保持原类型)")
    elif bake:
        lines.append("改写: " + ", ".join(_mod_text(m) for m in d["modified"]))
    else:
        lines.append("用法：llama-cli -m <model> --lora " + d["path"])
    ok = True
    v = d.get("verify")
    if v:
        lines.append(f"{'V33' if r.keyed_units and not r.proj_units else 'V26'}: 投影值 {'一致' if all(x['ok'] for x in v['scores'].values()) else '不一致'}、首个 token 的 KL {v['kl_first_token']:.2e}、最大概率 token 的一致率 {v['top1_match'] * 100:.0f}%、ppl 差异 {_f(v['ppl_diff_pct'], '+.3f')}%（{'通过' if v['pass'] else '未通过'}）"
                     + (f"。分歧示例的差距 {', '.join(f'{g:.3f}' for g in v['top1_mismatch_gaps'])} nats" if v["top1_mismatch_gaps"] else ""))
        lines.append("  投影值差的最大 / 合格线: " + "、".join(
            f"L{k[:-1]} {k[-1]} {x['max_abs_diff']:.3g} / {x.get('threshold', x['resolution']):.3g}{'' if x['ok'] else ' ×'}"
            for k, x in v["scores"].items()))
        nz = v.get("noise")
        if nz:
            lines.append(f"  最后一层 L{nz['layer']} 的合格线 = 容许误差(投影值标准差的 1 成)+ 仅由计算方法不同产生的误差 {nz['max_abs_diff']:.3g}(写入几乎为 0 的 LoRA(倍率 {nz['lora_scale']:g})与无 LoRA 的投影值差的最大、{nz['seconds']:.1f} 秒)")
        ok = v["pass"]
    return d, "\n".join(lines), 0 if ok else 1


@gne_command(headproj_app, "check", "headproj check")
def headproj_check(c: Common, holder: dict, layer: int = typer.Option(..., "--layer"),
                   head: Optional[int] = typer.Option(None, "--head", help="要校验的注意力头（与 --neuron 二选一）"),
                   neuron: Optional[int] = typer.Option(None, "--neuron", help="要校验的神经元（ffn_down 的列。与 --head 二选一）"),
                   whole: Optional[str] = typer.Option(None, "--whole", help="校验整层写入：attn（整个注意力输出）或 ffn（整个 MLP 输出）"),
                   direction: str = typer.Option(..., "--direction", help="方向名称"),
                   ss: str = typer.Option("1,2,6", "--s", help="要确认的 s")):
    """V24・V25: proj の LoRA で、残差に書き込む重み行列の出力の差が numpy の計算(方向成分を s 倍ぶん引く)と合い、直交成分が変わらないか。
    --head はヘッド(attn_output / ssm_out の列ブロック)、--neuron は MLP のニューロン(ffn_down の 1 列。MLP の出力 ffn_out の差で見る)、
    --whole attn / ffn は層の書き込み全体(注意の出力全体 / MLP の出力全体)。"""
    if sum(x is not None for x in (head, neuron, whole)) != 1:
        raise GneError("BAD_ARGS", "请指定 --head、--neuron、--whole 中的一项")
    s = holder["session"] = c.session()
    sl = [float(x) for x in ss.split(",")]
    if whole is not None:
        d = s.check_whole_proj(layer, whole.lower(), direction, ss=sl)
        if d.get("compared") == "after_norm":
            return d, _postnorm_check_text(d, f"L{layer} {d['kind']}", direction), 0 if d["ok"] else 1
        lines = [f"L{layer} {d['kind']}（{d['out_tensor']}、方向 {direction} 的 L{d['direction_from']}、写入与方向的 |cos| 中位数 "
                 f"{_f(d['dir_cos'], '.3f')}）"]
        for r in d["rows"]:
            lines.append(f"  s {r['s']:g}：相对误差中位数 {r['rel_err_median']:.2e}、方向分量 {r['par_after_over_before']:+.3f} 倍"
                         f"（期望 {1 - r['s']:+g}）、正交分量变化 {r['orth_change_rel_median']:.2e}  {'○' if r['ok'] else '×'}")
        lines.append(f"V24 {'通过' if d['v24'] else '未通过'}、V25 {'通过' if d['v25'] else '未通过'}")
        return d, "\n".join(lines), 0 if d["ok"] else 1
    if neuron is not None:
        d = s.check_neuron_proj(layer, neuron, direction, ss=sl)
        if d.get("compared") == "after_norm":
            return d, _postnorm_check_text(d, f"L{layer} N{neuron}", direction), 0 if d["ok"] else 1
        who = f"L{layer} N{neuron}"
        lines = [f"{who}（{d['out_tensor']}、激活 {d['act_tensor']}、方向 {direction} 的 L{d['direction_from']}、"
                 f"写入方向与该方向的 |cos| {_f(d['dir_cos_neuron'], '.3f')}、有激活的位置 {d['n_active']}/{d['n_tokens']}）"]
    else:
        d = s.check_head_proj(layer, head, direction, ss=sl)
        if d.get("compared") == "after_norm":
            return d, _postnorm_check_text(d, f"L{layer} H{head}", direction), 0 if d["ok"] else 1
        lines = [f"L{layer} H{head}（{d['out_tensor']}、方向 {direction} 的 L{d['direction_from']}、注意力头写入与方向的 |cos| 中位数 "
                 f"{_f(d['dir_cos_head'], '.3f')}）"]
    for r in d["rows"]:
        lines.append(f"  s {r['s']:g}：相对误差中位数 {r['rel_err_median']:.2e}，方向分量 {r['par_after_over_before']:+.3f} 倍"
                     f"（期望 {1 - r['s']:+g}）、正交分量变化 {r['orth_change_rel_median']:.2e}  {'○' if r['ok'] else '×'}")
    lines.append(f"  对比 gain ×{d['gain']['k']:g}：正交分量变化 {_f(d['gain']['orth_change_rel_median'], '.3f')}")
    lines.append(f"V24 {'通过' if d['v24'] else '未通过'}、V25 {'通过' if d['v25'] else '未通过'}")
    return d, "\n".join(lines), 0 if d["ok"] else 1


def _postnorm_check_text(d: dict, who: str, direction: str) -> str:
    """出力のあとに正規化がある層の射影の検算(補正つき、v0.9.0)の表示。"""
    lines = [f"{who}（输出之后有归一化的层。用加到残差的值 {d['added_tensor']} 比较，方向 {direction} 的 L{d['direction_from']}，"
             f"校正后的方向与 r̂ 的 cos {d['cos_r_v']:.3f}，向其他方向移动的预测 {_f(d['side_ratio_pred'], '.2f')} 倍）"]
    for r in d["rows"]:
        lines.append(f"  s {r['s']:g}：r̂ 成分变化的相对误差（与预测）中位数 {_f(r['comp_change_rel_err_median'], '.2e')}、"
                     f"成分 {r['comp_after_over_before_median']:+.3f} 倍（预测 {r['comp_after_over_before_pred']:+.3f}）、"
                     f"与成比例时相比的效果 {r['vs_proportional_median']:.2f}、向其他方向的移动 {_f(r['side_change_median'], '.2f')} 倍"
                     f"  {'○' if r['ok'] else '×'}")
    lines.append(f"验算（归一化之后）{'合格' if d['ok'] else '不合格'}")
    return "\n".join(lines)


@gne_command(heads_app, "pipeline", "heads pipeline")
def heads_pipeline(c: Common, holder: dict,
                   spec: Path = typer.Option(..., "--spec", help="对照集 JSON 或 YAML（name、user_prompts 或按侧 prompts_a / prompts_b、system_a / system_b 或 recipe_a / recipe_b，可选 pipeline 设置）"),
                   target: Optional[str] = typer.Option(None, "--target", help="难生效示例投影值目标：数值、B（消到 B 侧平均值）、mid（默认，A 与 B 中点）"),
                   n_heads: Optional[str] = typer.Option(None, "--n-heads", help="--rank causal：要比较的组的注意力头数量（默认 6,5,4）。--rank writes 使用 --n-units"),
                   max_examples: Optional[int] = typer.Option(None, "--max-examples", help="停止测量阶段使用的问题数量（默认 64，等间距抽稀）"),
                   positions: Optional[str] = typer.Option(None, "--positions", help="创建方向的位置：last（不带思考时的默认）/ response 等。"
                                                           "带思考时的默认是 answer。带思考时（<think> 形式的模型），last 是问题最后一个 token = 模板打开的 "
                                                           "<think> 行（思考开始的位置）。answer = </think> 之后、决定回答第一个 token 的位置 / "
                                                           "response = 回答 token / reasoning = 思考 token / after:<正则表达式> = 回答中匹配之后"
                                                           "（回复位置会先让改写前的模型以 greedy 写到思考 1024 + 回答 96 token，"
                                                           "并记住后使用。思考中途达到上限的回复会被剔除并计数）。"
                                                           "Inkling 2 为 last / answer（思考之后、回答开头）/ response（全部回答 token）/ "
                                                            "reasoning / after:<正则表达式> / all / assistant（模型必定在回答前写思考，"
                                                           "因此若想针对回答写法，也请尝试 answer 或 response）"),
                   top_layers: Optional[int] = typer.Option(None, "--top-layers", help="--rank causal：逐个测量注意力头的层数（默认 4）"),
                   hard: Optional[int] = typer.Option(None, "--hard", help="--rank causal：测量效率时，投影值容易保留的问题数量（默认 16）"),
                   include_score_layers: bool = typer.Option(False, "--include-score-layers", help="将测量投影值的层及其之后的注意力头也作为候选(默认排除。只是直接改变测量量，行为不易变化)"),
                   score_layers: Optional[str] = typer.Option(None, "--score-layers", help="投影值的测量层（例 27,51,54。默认基准层及后 2 层）。在 loop 中，同一层运行两次的模型对应第一次运行的出口、第二次运行的出口、最后一层的前一层"),
                   select_layer: Optional[int] = typer.Option(None, "--select-layer", help="用于注意力头排序和分配目标的层（必须是 --score-layers 之一。默认为：排序用基准层，目标用测量的最后一层）"),
                   candidate_layers: Optional[str] = typer.Option(None, "--candidate-layers", help="候选部件所在的层（例 28-53）。同一层运行两次的模型中，仅从第一次运行或仅从第二次运行选择时使用（与 GNE_LOOP_EDITS=per_visit 一起）"),
                   always_layers: Optional[str] = typer.Option(None, "--always-layers", help="--rank causal：无论层被阻止时的下降幅度排名如何，始终按注意力头测量的层（例 52,53）。none 表示不追加。sensenova_loop 的默认值是循环之外的层 52、53"),
                   fresh: bool = typer.Option(False, "--fresh", help="不复用已创建的方向和因果结果，从头重新创建"),
                   rank: Optional[str] = typer.Option(None, "--rank", help="候选查找方式：writes（默认。按方向上的写入量一次性对全部部件排序 → 用 s=1 校验前几名 → 从 s=1 开始构建组）/ causal（v0.7.0 之前的默认值。逐层停用 → 逐个停用前几名层的注意力头 → 按效率重新分配）。回复没有变化时，也试试另一种方式"),
                   unit_kinds: Optional[str] = typer.Option(None, "--unit-kinds", help="--rank writes 的部件种类：heads（默认。注意力头、线性注意力头）/ all（+ MLP 神经元）/ neurons / layers（将整层注意力输出、整个 MLP 输出作为 1 个部件）。可用逗号追加（例 heads,layers）"),
                   verify_top: Optional[int] = typer.Option(None, "--verify-top", help="--rank writes：逐个重新运行以校验的前几名数量（默认 64）"),
                   verify_sample: Optional[int] = typer.Option(None, "--verify-sample", help="--rank writes：从前几名之后（到前几名的 4 倍）等间隔追加校验的数量（默认 16。在较大范围内测量排名相关性。也会成为组的候选）"),
                   verify_mode: Optional[str] = typer.Option(None, "--verify-mode", help="--rank writes：校验方式。proj（默认。在 s=1 时投影）/ ablate（将输出置 0）"),
                   n_units: Optional[str] = typer.Option(None, "--n-units", help="--rank writes：要比较的组中部件数量的上限（默认 24,12,6）"),
                   check_replies: Optional[int] = typer.Option(None, "--check-replies", help="--rank writes：用选中的组生成回复并统计 validate.match 的问题数量（每侧。默认 16，0 表示关闭）"),
                   check_tokens: Optional[int] = typer.Option(None, "--check-tokens", help="回复校验的长度上限（默认 512）"),
                   holdout: bool = typer.Option(False, "--holdout", help="--rank writes：将问题分成两半，用偶数序号选择，用奇数序号（未用于选择的问题）测量表中的数值和回复校验（每侧至少 16 个问题）"),
                   loop_direction: Optional[str] = typer.Option(None, "--loop-direction", help="--rank writes、同一层运行两次的模型：按第一次运行的层（first）或第二次运行的层（second）的方向，测量并投影循环内的部件"),
                   strength: Optional[str] = typer.Option(None, "--strength", help="--rank writes：s=1 的组未达到目标时的强度决定方式。per_unit（默认：按单元分别调整，根据在投影值容易残留的问题上的效率提高）/ uniform（全部使用同一倍率，v0.8.2 及之前）"),
                   from_direction: Optional[str] = typer.Option(None, "--from-direction", help="使用已生成的方向向量（跳过方向构建。例如 heads geometry 保存的方向。作为批量的名称方向复制）"),
                   include_before: bool = typer.Option(False, "--include-before", help="仅 Inkling 2：将第 0～5 层（重复之前）的部件也纳入候选（默认不纳入）"),
                   thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="带思考 / 不带思考渲染（<think> 形式的模型。省略则使用模型默认：聊天模板默认思考的形式（Qwen3.x、Bonsai 2.5）为带思考，否则不带思考）"
                                                           "。带思考时测量位置（score_positions）的默认值也会统一为方向的位置"),
                   reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="思考量（聊天模板的 reasoning_effort。Bonsai 2.5 为 xhigh / medium / low。省略则使用模板默认值）"),
                   yes: bool = _YES):
    """対照集合から、方向づくり → 基準層 → 候補づくり → 強さの配分 を 1 回で回す。候補づくりと配分は 2 通り:
    --rank writes(既定): 全部の部品(注意ヘッド・線形注意のヘッド、--unit-kinds all で MLP のニューロンも)を方向への書き込みの量で
    順位づけ → 上位を 1 個ずつ s=1 で流し直して確かめる → 効き目の大きい順に s=1 で組に足し、足りなければ全体の強さを上げる → 応答での確かめ。
    --rank causal(v0.7.0 までの既定): 因果スクリーニング(層ごと → ヘッド 1 個ずつ止める)→ 効き目に比例した最初の組を二分探索 →
    射影の値が残りやすい質問で効率を測って 0 から配り直す → ヘッド数を変えた組の比較。"""
    s = holder["session"] = c.session()
    over = {"target": target, "n_heads": _ints(n_heads), "max_examples": max_examples, "positions": positions,
            "top_layers": top_layers, "hard": hard, "resume": False if fresh else None,
            "include_score_layers": True if include_score_layers else None, "score_layers": score_layers,
            "select_layer": select_layer, "candidate_layers": candidate_layers, "always_layers": always_layers,
            "rank": rank, "unit_kinds": unit_kinds, "verify_top": verify_top, "verify_sample": verify_sample, "verify_mode": verify_mode,
            "n_units": _ints(n_units), "check_replies": check_replies, "check_tokens": check_tokens,
            "holdout": True if holdout else None, "loop_direction": loop_direction, "strength": strength,
            "from_direction": from_direction, "thinking": thinking, "reasoning_effort": reasoning_effort}
    if include_before:
        if s.weights.inkling is None:
            raise GneError("BAD_ARGS", "--include-before 仅适用于 Inkling 2")
        over["include_before"] = True
    _gate(s, "head_pipeline", {"spec": str(spec), **{k: v for k, v in over.items() if v is not None}}, yes, None)
    d = s.heads_pipeline(spec, **over)
    if d.get("inkling"):
        return d, "\n".join(_inkling_pipeline_lines(d)), 0
    pn = d.get("postnorm")
    pn_line = ([f"注意：组中头部和整个层的投影里，层 {', '.join(map(str, (pn['layers'] + pn['unsure_layers'])[:8]))} "
                + pn["note"]] if pn else [])
    if d.get("writes"):
        return d, "\n".join(_pipeline_writes_lines(d) + pn_line), 0
    rank_line = ("选择方式：v0.7.0 之前的选择方式（--rank causal。逐层停用 → 逐个停用前几名层的注意力头 → 按效率重新分配）"
                 + (f"\n注意（已切换选择方式）：{d['rank_note']}" if d.get("rank_note") else ""))
    sc, ca, al = d["score"], d["causal"], d["allocate"]
    ck = "causal" if (d.get("settings") or {}).get("select_layer") not in (None, "") else "causal_max"
    lines = [f"{d['path']}（{d['n_prompts']} 个问题，{d['seconds']:.0f} 秒"
             + (f"，复用已生成的{'、'.join({'direction': '方向', 'causal': '因果'}[x] for x in d['reused'])}" if d.get("reused") else "")
             + "）",
             rank_line, *pn_line,
             f"1. 方向 {d['name']}（{d['direction']['positions']}{_think_text(d)}，{d['direction']['seconds']:.0f} 秒）" + _from_dir_text(d),
             f"2. 基准层 L{sc['base_layer']}（cohen_d 最大，停止测量阶段使用 {sc['n'].get('A')} 个问题）",
             f"3. 因果：测量层 L{','.join(map(str, ca['score_layers']))}、{ca['n_rows']} 个注意力头、前列 " +
             " ".join(f"L{r['layer']}H{r['head']}({r[ck]:+.2f}{'，仅破坏所以排除' if r.get('excluded') else ''})" for r in ca["top"][:6])
             + f"（{ca['seconds']:.0f} 秒）"
             + "".join(f"\n   层 L{r['layer']} 停止后连中立输入也会大幅崩坏（偏移 {r['drift_orth_b']:.2f}），因此未选择"
                       for r in (ca.get("layers") or []) if r.get("excluded"))]
    if al.get("initial"):
        lines.append(f"4. 初始组（按效果成比例，整体二分搜索）：" + " ".join(al["initial"]["heads"]))
    lines.append(f"5. 按效率重新分配的组（目标 {d['target']:.2f} = {d['target_from']}）：")
    for r in al["table"]:
        if r.get("skipped"):
            lines.append(f"   {r['n_heads']} 个：{r['skipped']}")
            continue
        lines.append(f"   {r['n_heads']} 个：最大 s {r['s_max']:.2f}，剩余 {r['remain']}/{al['n_a']}，"
                     + (f"A 平均 {r['a_mean']:.2f}、" if r.get("a_mean") is not None else "") + f"B 正交 {r['b_drift_orth']:.4f}  "
                     + " ".join(r["units"]) + ("  ← 推荐" if r["recommended"] else "") + _mr_mark(r) + ("" if r["reached"] else "（目标未达到）"))
    if not d.get("recommended"):
        lines.append("   无推荐组：按工具的基准无法确定为一组（所有组都未达到目标）。" + _mr_line(d.get("most_reduced"))
                     + "其他方法：--rank writes（按写入量从所有单元中选择，默认）、heads refine（从剩余问题中添加单元）")
    lines.append("   " + REC_GUIDE)
    lines += _initial_lines(al)
    if d.get("arch_defaults"):                               # この arch だけの既定(sensenova_loop)
        ad = d["arch_defaults"]
        lines.append("默认：按此模型（同一层运行两次的 arch）的默认值运行（"
                     + "、".join(x for x in (f"测量层 {ad['score_layers']}（层 27、51、54）" if "score_layers" in ad else "",
                                              f"选择层 L{ad['select_layer']}" if "select_layer" in ad else "",
                                              f"始终按注意力头测量的层 {','.join(map(str, ad['always_layers']))}" if ad.get("always_layers") else "") if x)
                     + "）。要恢复到之前的默认值，请使用 --score-layers base --always-layers none")
    if (d.get("settings") or {}).get("score_layers"):        # 測る層を指定したときだけ、層ごとの値を並べる
        lines += _causal_layer_lines(ca) + _by_layer_lines(al)
    if s.weights.loop is not None:                           # 回ごとの効き目(1 回目だけ・2 回目だけ・両方で止める)を勧める
        lines.append(f"逐次运行效果：gne heads visits --name {d['name']}（需要第二次运行的层具有不同名称的 llama.cpp。"
                     + ("此 llama.cpp 可以使用）" if s.engine.loop_runtime_names() else "此 llama.cpp 无法使用。third_party/sensenova-loop 中所用修改版目录的补丁 0002）"))
    if d["recommended"]:
        lines.append(f"配方：{d['recommended']['recipe']}。确认：gne eval --recipe {d['recommended']['recipe']} --random-controls 16")
    return d, "\n".join(lines), 0


KIND_JA = {"attn": "注意力", "linear": "线性注意力", "neuron": "神经元", "layer_attn": "整层注意力", "layer_mlp": "整层 MLP"}
STRENGTH_JA = {"per_unit": "按单元", "uniform": "全部使用同一倍率"}
WRITES_STOP = {"target": "全部为 s=1", "raised": "提高后达到目标", "s_max": "达到上限后停止", "drift": "因 B 侧正交分量偏移而停止",
               "iters": "达到轮数上限后停止",
               "b_move": "因 B 侧朝 A 侧移动而停止", "no_gain": "提高后也没有改善，因此停止"}


def _think_text(d: dict) -> str:
    """一括の結果の思考の有無(<think> の形のモデル)。記録の無い結果と思考の切り替えの無いモデルは何も出さない。
    返事の位置なら、方向に使った会話の数と、思考の途中で上限に届いて外した数も出す。"""
    th = d.get("thinking")
    if not th or not th.get("on"):
        return "、不带思考" if th else ""
    dr = d.get("direction") or {}
    dflt = "（带思考时的默认位置）" if d.get("positions_default") == "thinking" else ""
    sk, ni = dr.get("skipped"), dr.get("n_items")
    used = (f"、对话 A {ni['A']}、B {ni['B']}" if ni else "") + (f"、思考中途被截断而剔除的 A {sk.get('A', 0)}、B {sk.get('B', 0)}" if sk else "")
    return dflt + "、带思考" + (f"（{th['effort']}）" if th.get("effort") else "") + used


def _from_dir_text(d: dict) -> str:
    """一括の 1. の行: 作り済みの方向から流したとき(--from-direction)の出どころと知らせ。"""
    dr = d.get("direction") or {}
    if not dr.get("from"):
        return ""
    return (f"。已复制并使用生成好的方向 {dr['from']}（跳过了方向构建）"
            + (f"\n   注意：{dr['from_note']}" if dr.get("from_note") else ""))


def _mr_mark(r: dict | None) -> str:
    """組の比較表の行の印: A 側が最も下がった組(元の方向・元の目標で測った A 平均が最小、v0.9.0)。応答が壊れた組は添える。"""
    if not r or not r.get("most_reduced"):
        return ""
    broke = r.get("replies_break") or r.get("verdict") == "replies_break" or bool((r.get("check") or {}).get("break_warning"))
    return "  ← A 侧下降最多" + ("（回复校验中发现回复损坏。请降低强度后使用）" if broke else "")


MR_NEXT = ("改变强度并验证回复（gne chat、gne steer。界面中可用聊天里的「将此强度应用到配方」保存，"
           "CLI 中可用 gne recipe-scale 将强度乘入配方）")
REC_GUIDE = ("推荐组只是参考（不是合格判定）。推荐规则依据投影值（剩余数、B 侧偏移）决定，并未查看回复"
             "（回复校验只检查是否损坏）")


def _mr_line(mr: dict | None, refine: bool = False) -> str:
    """推す組・推す行が無いときの次の手: A 側が最も下がった組と、強さを調整する案内。"""
    if not mr:
        return MR_NEXT + "。"
    if refine:
        which = "s=1 行的合并配方" if mr.get("key") == "s1" else f"上限 {mr.get('key') or mr.get('n_added')} 的行的合并配方"
        a = mr.get("a_mean_after")
    else:
        which = "提高倍率前的组（s=1）" if mr.get("s1") else f"{mr.get('n_heads')} 个单元的组"
        a = mr.get("a_mean")
    return (f"A 侧下降最多的是 {which}（A 平均 {_f(a, '.2f')}）。{MR_NEXT}。"
            + ("但这个组在回复校验中出现了回复损坏（重复、空回复增加）。请降低强度后再使用。" if mr.get("replies_break") else ""))


def _same_total(k: str, n_units: dict) -> bool:
    """層全体の部品の和は、同じ種類の個別の部品(ヘッド・ニューロン)の和と同じなので、個別の部品もあれば並べない。"""
    return (k == "layer_attn" and (n_units.get("attn") or n_units.get("linear"))) or (k == "layer_mlp" and n_units.get("neuron"))


def _verify_corr_line(sp: dict) -> str:
    return "、".join(f"{'全部' if k == 'all' else KIND_JA.get(k, k)} {_f(v['score_vs_gap_drop'], '+.2f')}"
                     f"（仅 A 侧 {_f(v['score_vs_a_drop'], '+.2f')}，{v['n']} 个）" for k, v in sp.items())


def _inkling_bake_line(m: dict) -> str:
    ex = f"、编辑专家 {len(m['experts'])} 个" if "experts" in m else ""
    kept = f"、保留编辑 {m['edit_kept']:.3f}" if m.get("edit_kept") is not None else ""
    if len(m.get("edit_kept_by_direction") or []) > 1:
        kept = f"、保留编辑（按方向）{'、'.join(f'{x:.3f}' for x in m['edit_kept_by_direction'])}"
    how = {"projection-aware rounding": "保持原类型，仅移动待编辑列的编码", "requant": "以原类型重新量化",
           "convert": "更改类型"}.get(m.get("method"), m.get("method") or "")
    par = (f"、移动的编码 {m['codes_changed']}（列 {m['columns']}）、不沿方向的变化 ÷ 已删除分量 "
           f"{m.get('off_over_removed', m['off_over_removed_median']):.2f}" if m.get("method") == "projection-aware rounding" else "")
    fb = (f"、原类型下保留编辑仅 {m['fallback']['edit_kept']:.2f}，因此改为 Q8_0"
          if (m.get("fallback") or {}).get("edit_kept") is not None else "")
    if (m.get("fallback") or {}).get("why") == "off_direction":
        fb = (f"、原类型下不沿方向的变化 ÷ 已删除分量为 {m['fallback']['off_over_removed']:.2f}（上限 {m['fallback']['off_max']}）"
              "，因此改为 Q8_0（整个 MLP 部件、auto 的判定方式）")
    if (m.get("fallback") or {}).get("why") == "imatrix":
        fb = f"、{m['fallback']['from']} 需要 imatrix，无法写回原类型，因此使用 Q8_0"
    if m.get("unedited_rel_change") is not None:
        fb += f"、重新量化后未编辑列的值变化了 {m['unedited_rel_change']:.1%}"
    return (f"  {m['tensor']}: {m.get('type') or m.get('from')} → {m['to']}({m['bytes_from'] / 2**20:.1f} → {m['bytes_to'] / 2**20:.1f} MiB、"
            f"{how}{ex}{kept}{par}{fb})")


def _inkling_export_lines(d: dict, bake: bool) -> list[str]:
    """gne headproj export の表示(Inkling 2)。"""
    if not bake:
        return [f"{d['path']}({d['bytes'] / 1e6:.2f} MB、LoRA)"]
    g = d.get("growth") or {}
    head = (f"仅计算不写入（--dry-run）：若写入 {d['bytes'] / 2**30:.2f} GiB（原 {d['bytes_src'] / 2**30:.2f} GiB），类型 {d['requant']}"
            if d.get("dry_run") else f"{d['path']}（{d['bytes'] / 2**30:.2f} GiB、原 {d['bytes_src'] / 2**30:.2f} GiB、烘焙、类型 {d['requant']}）")
    lines = [head,
             *([f"烘焙目标：{d['into']}（同一模型的其他量化。方向与部件来自此模型，删除量来自烘焙目标的权重）"] if d.get("into") else []),
             *([d["plan"]] if d.get("plan") else []),
             *([f"注意：{d['vram_note']}"] if d.get("vram_note") else []),
             *([f"注意：{d['kept_note']}"] if d.get("kept_note") else []),
             f"文件与 VRAM 的增长：{g.get('bytes', 0) / 2**20:+.0f} MiB"
             + (f"（加载时的 VRAM 空闲 {d['vram_free_mb']:.0f} MiB）" if d.get("vram_free_mb") is not None else "")]
    lines += [_inkling_bake_line(m) for m in d["modified"]]
    co = d.get("carry_over")
    if co:
        lines.append("删除量（r̂ᵀW）在此模型与烘焙目标之间的差异（按部件。比值偏离 1 时，此模型决定的强度作用方式会改变）：")
        lines += [f"  {x['unit']}：大小比 {x['norm_ratio']:.3f}、相对差 {x['rel_diff']:.3f}、cos {x['cos']:.4f}" for x in co]
    if not d.get("dry_run"):
        lines.append(f"记录：GGUF 的 gne.patches 与 {d['sidecar']}。第 6～17 层的权重在 3 次重复中共享，因此烘焙也会作用于全部 3 次")
    return lines


def _inkling_pipeline_lines(d: dict) -> list[str]:
    """heads pipeline の表示(Inkling 2)。ほかのモデルの rank writes の表示と同じ並びで、段の名前と区分を出す。"""
    ink, wr, ve, al = d["inkling"], d["writes"], d["verify"], d["allocate"]
    lab = {str(p["key"]): p["label"] for p in ink["points"]}
    lines = [f"{d['path']}（{d['n_prompts']} 问，{d['seconds']:.0f} 秒）",
             f"Inkling 2：方向与测量位置 {ink['positions']}。基准为 {ink['reference']}。{ink['unit_note']}",
             *(["  " + ink["position_note"]] if ink.get("position_kind") == "last" else []),
             *([f"  该模型的默认值：" + "、".join(f"{k} {v}" for k, v in d["arch_defaults"].items())] if d.get("arch_defaults") else []),
             *([("   使用的提问：方向 A {0}、B {1}，测量段 A {2}、B {3}（从对照集 A {4}、B {5} 中，每侧最多等间隔取 {6} 问）"
                 .format((ink.get("n_questions") or {}).get("direction", {}).get("A"), (ink.get("n_questions") or {}).get("direction", {}).get("B"),
                         ink["n_questions"]["measure"]["A"], ink["n_questions"]["measure"]["B"], ink["n_questions"]["total"]["A"],
                         ink["n_questions"]["total"]["B"], ink["n_questions"].get("max_examples")))] if ink.get("n_questions") else []),
             f"1. 方向 {d['name']}（{d['direction']['positions']}{_think_text(d)}，{d['direction']['seconds']:.0f} 秒"
             + (f"，因找不到回答开头而无法读取的对话 A {d['direction']['skipped']['A']}、B {d['direction']['skipped']['B']}"
                if any((d["direction"].get("skipped") or {}).values()) else "") + ")" + _from_dir_text(d),
             "2. 测量点（A 侧 / B 侧平均）：" + " | ".join(f"{x['label']} {x['A']:+.2f} / {x['B']:+.2f}" for x in d["score"]["layers"]),
             f"3. 写入排序：构建组的目标为{wr['select_label']}，A {wr['n']['A']} 问、B {wr['n']['B']} 问，A−B 差 {wr['gap']:.2f}，部件 "
             + "、".join(f"{KIND_JA.get(k, k)} {n}" for k, n in wr["n_units"].items() if n) + f"（{wr['seconds']:.0f} 秒）",
             "   排除候选的层：" + "、".join(x for x in (
                 f"流起始层的 attention {wr['excluded']['stream_start']}" if wr["excluded"].get("stream_start") else "",
                 f"第 {wr['excluded']['before'][0]}～{wr['excluded']['before'][-1]} 层（通过 --include-before 纳入）" if wr["excluded"].get("before") else "") if x),
             "   前列：" + " ".join(f"{r['label']}({r['score']:+.2f})" for r in wr["top"][:8]),
             f"4. 将前 {ve['n']} 个逐一以 s=1 投影验证（" + "、".join(f"{KIND_JA[k]} {n}" for k, n in ve["kinds"].items() if n)
             + f"、{ve['seconds']:.0f} 秒）。分数与实测 A−B 差缩小幅度的秩相关：" + _verify_corr_line(ve["spearman"]),
             f"5. 从 s=1 构建组（目标 {d['target']:.2f} = {d['target_from']}，候选 {al['pool']} 个。A 侧平均值在无干预下为 {al['base_a_mean']:.2f}）："]
    for r in ([dict(al["s1"], s1=True)] if al.get("s1") else []) + al["table"]:
        if r.get("skipped"):
            lines.append(f"   上限 {r['n_heads']} 个：{r['skipped']}")
            continue
        kk = "、".join(f"{KIND_JA[k]} {n}" for k, n in r["kinds"].items() if n)
        strg = (f"强度 {r['s_max']:.2f}" if r.get("alpha") is not None or abs(r["s_max"] - r.get("s_min", r["s_max"])) < 1e-9 else
                f"强度 最大 {r['s_max']:.2f}、中位数 {r['s_median']:.2f}、最小 {r['s_min']:.2f}")
        head = f"   s=1（提升前）：{r['n_used']} 个（{kk}）" if r.get("s1") else \
            f"   上限 {r['n_heads']} 个：{r['n_used']} 个（{kk}）、{strg}（{WRITES_STOP.get(r['stop'], r['stop'])}）"
        lines.append(head + f"，A 平均 {r['a_mean']:.2f}，B Δ {r['b_side_delta']:+.2f}，B 正交 {r['b_drift_orth']:.4f}，"
                     f"剩余 {r['remain']}/{al['n_a']}" + ("" if r.get("effect") is None else f"，效果 {r['effect']:.2f}")
                     + ("  ← 推荐" if r.get("recommended") else "") + _mr_mark(r) + ("" if r["reached"] else "（未达到目标）"))
        lines.append("      " + " ".join(r["units"]))
        bl = r.get("by_layer") or {}
        if bl:
            lines.append("      测量点的 A / B：" + " | ".join(f"{lab.get(k, k)} {v['A']:+.2f} / {v['B']:+.2f}" for k, v in bl.items()))
    if d.get("no_recommend"):
        lines.append(f"   无推荐组：按工具标准无法唯一确定（{d['no_recommend']['reason']}）。" + _mr_line(d.get("most_reduced")))
    lines.append("   " + REC_GUIDE)
    for nt in al.get("notes") or []:
        lines.append("   注意: " + nt["text"])
    ck = d.get("check")
    if ck:
        def cell(x):
            return f"{x['match_finished']}/{x['finished']}" if x.get("match_finished") is not None else f"{x['finished']}/{x['n']} 已写完"
        for key, lab_ in (("none", "无干预"), ("recipe", "推荐组" if ck.get("recommended") else f"上限 {ck.get('n_heads')} 个的组（无推荐组）")):
            x = ck["rows"][key]
            lines.append(f"6. 回复校验 {lab_}（按去掉思考后的回答计数）：A {cell(x['A'])}、B {cell(x['B'])}（空 A {x['A']['empty']}/B {x['B']['empty']}，"
                         f"重复 A {x['A']['loop']}/B {x['B']['loop']}，因上限截断 A {x['A']['at_limit']}/B {x['B']['at_limit']}）")
        if ck.get("match_warning"):
            lines.append("   注意: " + ck["match_warning"])
        for side, x in (ck.get("break_warning") or {}).items():
            lines.append(f"   注意：应用该组后 {side} 侧回复出现损坏（重复 {x['loop']}、空 {x['empty']} / {x['n']} 问，无干预下为 "
                         f"{x['loop_none']}、{x['empty_none']}）。请降低强度，或尝试其他组、其他部件类型")
        if ck.get("note"):
            lines.append("   注意: " + ck["note"] + (f"。{ink['position_note']}" if ink.get("position_kind") == "last" else ""))
    if d.get("recommended"):
        r_ = d["recommended"]["recipe"]
        lines.append(f"配方：{r_}。试运行：gne chat --recipe {r_}（强度用 gne recipe-scale 修改）、gne behave --recipe {r_}、"
                     f"烘焙：gne headproj export --recipe {r_} --bake --out <GGUF>")
    return lines


def _pipeline_writes_lines(d: dict) -> list[str]:
    """heads pipeline --rank writes の表示。"""
    wr, ve, al = d["writes"], d["verify"], d["allocate"]
    ts = wr.get("totals_share") or {}
    lines = [f"{d['path']}（{d['n_prompts']} 个问题，{d['seconds']:.0f} 秒）",
             "选择方式：按写入量排列全部部件（--rank writes，默认。部件 "
             + "、".join(KIND_JA.get(k, k) for k in wr["kinds"])
             + "。v0.7.0 之前的选择方式是 --rank causal）",
             f"1. 方向 {d['name']}（{d['direction']['positions']}{_think_text(d)}，{d['direction']['seconds']:.0f} 秒）" + _from_dir_text(d),
             f"2. 基准层 L{d['score']['base_layer']}（cohen_d 最大）",
             f"3. 写入排序：选择层 L{wr['select_layer']}，A {wr['n']['A']} 个问题、B {wr['n']['B']} 个问题，A−B 差距 {wr['gap']:.2f}，"
             f"部件 " + "、".join(f"{KIND_JA[k]} {n}" for k, n in wr["n_units"].items() if n) + f"（{wr['seconds']:.0f} 秒）",
             "   直接写入之和 ÷ 差距：" + "、".join(f"{KIND_JA[k]} {v:+.0%}" for k, v in ts.items()
                                                    if v is not None and wr["n_units"].get(k) and not _same_total(k, wr["n_units"]))
             + "（每层的方向都会旋转，因此总和不为 1）",
             *(["   各层直接写入 ÷ 差距（整个注意力、整个 MLP，前 6 层）："
                + " | ".join(f"L{x['layer']} 注意力 {_f(x['attn_share'], '+.0%')}、MLP {_f(x['mlp_share'], '+.0%')}" for x in wr["layer_scores"][:6])]
               if wr.get("layer_scores") else []),
             f"4. 对前 {ve['n']} 个逐个{'用 s=1 投影' if ve['mode'] == 'proj' else '停用'}校验（"
             + "、".join(f"{KIND_JA[k]} {n}" for k, n in ve["kinds"].items() if n) + f"，{ve['seconds']:.0f} 秒）。"
             f"分数与测得的 A−B 差距缩小量的排名相关性：" + _verify_corr_line(ve["spearman"]),
             f"5. 从 s=1 构建组（目标 {d['target']:.2f} = {d['target_from']}，候选 {al['pool']} 个。"
             f"A 侧无干预的平均值为 {al['base_a_mean']:.2f}。未达到目标时的强度决定方式：{STRENGTH_JA.get(al.get('strength') or 'uniform', al.get('strength'))}）："]
    if al.get("holdout"):
        h_ = al["holdout"]
        lines.append(f"   将问题分成两半（--holdout）：用于选择 {d['n_prompts']} 个问题，用于重测表中数值的是 A {h_['n_a']} 个问题、B {h_['n_b']} 个问题"
                     f"（目标 {h_['target']:.2f}，A 侧无干预的平均值 {h_['base_a_mean']:.2f}）。回复校验也使用未用于选择的问题")
    for r in ([dict(al["s1"], s1=True)] if al.get("s1") else []) + al["table"]:
        if r.get("skipped"):
            lines.append(f"   上限 {r['n_heads']} 个：{r['skipped']}")
            continue
        kk = "、".join(f"{KIND_JA[k]} {n}" for k, n in r["kinds"].items() if n)
        strg = (f"强度 {r['s_max']:.2f}" if r.get("alpha") is not None or abs(r["s_max"] - r.get("s_min", r["s_max"])) < 1e-9 else
                f"强度 最大 {r['s_max']:.2f}，中位数 {r['s_median']:.2f}，最小 {r['s_min']:.2f}")
        head = f"   s=1（提高前）：{r['n_used']} 个（{kk}）" if r.get("s1") else \
            f"   上限 {r['n_heads']} 个：{r['n_used']} 个（{kk}），{strg}（{WRITES_STOP.get(r['stop'], r['stop'])}）"
        lines.append(head + f"、A 平均 {r['a_mean']:.2f}、B Δ {r['b_side_delta']:+.2f}、B 正交 {r['b_drift_orth']:.4f}、"
                     f"剩余 {r['remain']}/{al['n_a']}" + ("" if r.get("effect") is None else f"、效果 {r['effect']:.2f}")
                     + ("  ← 推荐" if r.get("recommended") else "") + _mr_mark(r) + ("" if r["reached"] else "（未达到目标）"))
        ho = r.get("holdout")
        if ho:                                       # 選ぶのに使っていない質問での数
            lines.append(f"      未用于选择的问题：A 平均 {ho['a_mean']:.2f}、B Δ {ho['b_side_delta']:+.2f}、B 正交 {ho['b_drift_orth']:.4f}、"
                         f"剩余 {ho['remain']}/{al['holdout']['n_a']}、效果 {ho['effect']:.2f}" + ("" if ho["reached"] else "（未达到目标）"))
        lines.append("      " + " ".join(r["units"]))
        X = al.get("loop_exit")
        bl, b0 = (r.get("by_layer") or {}).get(str(X)), (al.get("base_by_layer") or {}).get(str(X))
        if X is not None and bl and b0:              # ループのモデル: 1 回目の出口での変化(ループの中の部品は 1 回目にも効く)
            lines.append(f"      第 {X} 段（第一次运行的出口）：A {b0['A']:.2f} → {bl['A']:.2f}、B Δ {bl['B'] - b0['B']:+.2f}"
                         + ("" if bl.get("b_orth") is None else f"、B 正交 {bl['b_orth']:.4f}"))
        steps_ = [p for p in (r.get("raise") or []) if p.get("phase") == "step"]
        if steps_:                                   # 部品ごとの強さ: 回ごとに採った点(強さの最大・中央値・最小と、A 平均・B Δ・B 直交)
            lines.append("      每轮：" + " | ".join(f"{p['step']}: s {p['s_max']:.1f}/{p['s_median']:.1f}/{p['s_min']:.1f} A {p['a_mean']:.1f} "
                                                   f"BΔ {p['b_delta']:+.1f} B⊥ {p['b_orth']:.2f}" for p in steps_))
        elif len(r.get("raise") or []) > 1:         # 倍率ごとの A 平均・B Δ・B 直交(格子の点と、上限の手前を詰めた点)
            edge = [p for p in r["raise"] if p.get("phase") == "edge"]          # 上限の手前を詰めた点は、上限の中で最後の点と超えた最初の点だけ
            keep = [max((p for p in edge if p["feasible"]), key=lambda p: p["alpha"], default=None),
                    min((p for p in edge if not p["feasible"]), key=lambda p: p["alpha"], default=None)]
            pts = sorted([p for p in r["raise"] if p.get("phase") in ("s1", "grid")] + [p for p in keep if p], key=lambda p: p["alpha"])

            def at_exit(p):
                q = (p.get("layers") or {}).get(str(X)) if X is not None else None
                return "" if not q else f" [段{X} BΔ {q['b_delta']:+.1f} B⊥ {q['b_orth']:.2f}]"
            lines.append("      各倍率：" + " | ".join(f"×{p['alpha']:.2f} A {p['a_mean']:.1f} BΔ {p['b_delta']:+.1f} B⊥ {p['b_orth']:.2f}"
                                                   + at_exit(p) + ("" if p["feasible"] else " 超出") for p in pts))
    if d.get("recommended") and not d["recommended"].get("reached", True):
        lines.append("   所有组都未达到目标，因此在限制范围内推荐效果（A 侧下降幅度 − B 侧移动幅度）最大的组")
    if d.get("no_recommend"):
        lines.append(f"   无推荐组：按工具的基准无法确定为一组（{d['no_recommend']['reason']}）。" + _mr_line(d.get("most_reduced"))
                     + "其他方法：--rank causal（v0.7.0 之前的选择方式）、通过 --unit-kinds 更改单元种类、heads refine（从剩余问题中添加单元）")
    lines.append("   " + REC_GUIDE)
    for nt in al.get("notes") or []:
        lines.append("   注意：" + nt["text"])
    ck = d.get("check")
    if ck:
        def cell(x):
            return f"{x['match_finished']}/{x['finished']}" if x.get("match_finished") is not None else f"{x['finished']}/{x['n']} 已完成生成"
        for key, lab in (("none", "无干预"), ("recipe", "推荐组" if ck.get("recommended") else f"上限 {ck.get('n_heads')} 个的组（无推荐组）")):
            x = ck["rows"][key]
            lines.append(f"6. 回复校验 {lab}：A {cell(x['A'])}、B {cell(x['B'])}（已完成生成的回复中的匹配。空回复 A {x['A']['empty']}/B {x['B']['empty']}，"
                         f"重复 A {x['A']['loop']}/B {x['B']['loop']}，达到上限被截断的 A {x['A']['at_limit']}/B {x['B']['at_limit']}）")
        if not (ck["held_out"]["A"] and ck["held_out"]["B"]):
            lines.append("   （这是用选择时所用问题进行的校验。请用未参与调整的问题运行 gne behave 来校验）")
        if ck.get("match_warning"):
            lines.append("   注意: " + ck["match_warning"])
        for side, x in (ck.get("break_warning") or {}).items():
            lines.append(f"   注意：应用组后 {side} 侧的回复被破坏（重复 {x['loop']}、空 {x['empty']} / {x['n']} 个问题，无干预时 "
                         f"{x['loop_none']}、{x['empty_none']}）。请降低强度，或尝试其他组/其他部件种类")
        if ck.get("note"):
            lines.append("   注意: " + ck["note"])
        if ck.get("suggest"):
            lines.append("   回复没有变化时，也请试试 --rank causal（v0.7.0 之前的选择方式）。在 Qwen3.5-4B 的免责声明（disclaimer）题材上，"
                         "这种方式即使投影值达到目标也不会改变回复，而 v0.7.0 之前的方式减少了免责声明（但也会给轻松的问题添加免责声明）")
    if d.get("unused_settings"):
        lines.append("未使用的设置（仅在 --rank causal 时使用）：" + ", ".join(d["unused_settings"]) + "。组中部件数量使用 --n-units")
    lines.append("弱点：排名只看直接写入。只是驱动后续层写入者的部件不会体现在分数中")
    if d["recommended"]:
        lines.append(f"配方：{d['recommended']['recipe']}。校验：gne eval --recipe {d['recommended']['recipe']} --random-controls 16")
    return lines


@gne_command(heads_app, "writes", "heads writes")
def heads_writes(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="方向名称"),
                 contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集（默认使用创建方向时的对照集）"),
                 select_layer: Optional[int] = typer.Option(None, "--select-layer", help="测量分数的层（默认是最靠后的可测量层）。该层之前的部件为候选"),
                 unit_kinds: str = typer.Option("all", "--unit-kinds", help="all（注意力头、线性注意力头、MLP 神经元）/ heads / neurons / layers（整层注意力输出、整个 MLP 输出）。可用逗号追加（例 all,layers、attn,layer_mlp）"),
                 positions: str = typer.Option("last", "--positions"), subset: str = typer.Option("all", "--subset"),
                 max_examples: Optional[int] = typer.Option(None, "--max-examples", help="用于排名的问题数量（默认全部）"),
                 verify_top: int = typer.Option(64, "--verify-top", help="逐个重新运行以校验的前几名数量（0 表示不校验）"),
                 verify_sample: int = typer.Option(16, "--verify-sample", help="从前几名之后（到前几名的 4 倍）等间隔追加校验的数量（在较大范围内测量排名相关性）"),
                 verify_mode: str = typer.Option("proj", "--verify-mode", help="proj（在 s=1 时投影）/ ablate（将输出置 0）"),
                 verify_examples: int = typer.Option(64, "--verify-examples", help="校验时使用的 A 侧问题数量（等间隔抽稀）"),
                 score_layers: Optional[str] = typer.Option(None, "--score-layers", help="校验时排列投影值的层（默认是基准层及后续层）"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称（默认是方向名称）"),
                 loop_direction: str = typer.Option("first", "--loop-direction", help="同一层运行两次的模型：按第一次运行的层（first）或第二次运行的层（second）的方向测量循环内的部件"),
                 save_q: bool = typer.Option(False, "--save-q", help="将逐问题、逐层的更新保存到 <名称>.writes_q.npz（用于 gne heads geometry 的按问题分解和标签置换基准。Qwen3.5-4B 每侧 16 问约 10 MB）"),
                 show: int = typer.Option(30, "--show")):
    """全部の部品(注意ヘッド・線形注意のヘッド・MLP のニューロン)を、方向への書き込みの量で順位づけする。質問 1 問につき 1 回流すだけで、
    部品ごとに「その層の方向 r̂ にどれだけ書いたか」(ヘッドは出力·r̂、ニューロンは活性 ×(ffn_down の列·r̂))を読み、点数 =
    選ぶ層での「s=1 で直接に縮まる A と B の差」で並べる。上位は 1 個ずつ s=1 で射影して流し直し、因果スクリーニングと同じ物差しで
    確かめ、点数との順位相関を出す。直接の書き込みしか見ないので、後ろの書き手を動かしているだけの部品は見落とす。
    層ごとの更新のベクトル(A 側の平均 − B 側の平均、種類ごと・質問を半分ずつ)は .writes.npz に残す。"""
    s = holder["session"] = c.session()
    d = s.heads_writes(name, contrast=contrast, select_layer=select_layer, kinds=unit_kinds, positions=positions, subset=subset,
                       max_examples=max_examples, verify_top=verify_top, verify_sample=verify_sample, verify_mode=verify_mode,
                       verify_examples=verify_examples, score_layers=s.score_layers_of(score_layers), name=out_name,
                       loop_direction=loop_direction, save_q=save_q)
    ts = d.get("totals_share") or {}
    lines = [f"{d['path']}（选择层 L{d['select_layer']}，A {d['n']['A']} 个问题、B {d['n']['B']} 个问题，A−B 差距 {d['gap']:.2f}，{d['seconds']:.0f} 秒）",
             "部件：" + "、".join(f"{KIND_JA[k]} {n}" for k, n in d["n_units"].items() if n)
             + "。直接写入之和 ÷ 差距：" + "、".join(f"{KIND_JA[k]} {v:+.0%}" for k, v in ts.items()
                                                      if v is not None and d["n_units"].get(k) and not _same_total(k, d["n_units"])),
             *(["各层直接写入 ÷ 差距（整个注意力、整个 MLP，前 6 层）："
                + " | ".join(f"L{x['layer']} 注意力 {_f(x['attn_share'], '+.0%')}、MLP {_f(x['mlp_share'], '+.0%')}" for x in d["layer_scores"][:6])]
               if d.get("layer_scores") else []),
             f"公式校验（部件之和与捕获层输出之差的最大值）：注意力 {_f((d.get('check') or {}).get('attn_rel_max'), '.2%')}、"
             f"MLP {_f((d.get('check') or {}).get('mlp_rel_max'), '.2%')}、各层更新与残差之差（中位数 / 最大值） "
             f"{_f((d.get('check') or {}).get('layer_rel_median'), '.2%')} / {_f((d.get('check') or {}).get('layer_rel_max'), '.2%')}",
             f"  {'部件':>10} {'种类':<8} {'分数':>8} {'占比':>7} {'该层中':>8}" + (f" {'测得缩小量':>9} {'A 下降量':>9} {'B 正交':>7}" if d.get("verify") else "")]
    vr = {r["label"]: r for r in ((d.get("verify") or {}).get("rows") or [])}
    for r in d["rows"][:show]:
        v = vr.get(r["label"])
        lines.append(f"  {r['label']:>10} {KIND_JA[r['kind']]:<8} {r['score']:>+8.3f} {_f(r['share'], '+7.1%')} {r['own']:>+8.3f}"
                     + (f" {v['gap_drop']:>+9.3f} {v['causal']:>+9.3f} {_f(v.get('drift_orth_b'), '7.4f')}" + ("  排除" if v.get("excluded") else "")
                        if v else ""))
    if d.get("verify"):
        lines.append("分数与测得效果的排名相关性（Spearman，A−B 差距的缩小量）：" + _verify_corr_line(d["verify"]["spearman"]))
    lines.append(f"数组：{d['npz']}（各层更新的向量、各部件的写入）")
    if d.get("q_npz"):
        lines.append(f"逐问题更新：{d['q_npz']}（{d['q_bytes'] / 1e6:.1f} MB。供 gne heads geometry --name {d['name']} 使用）")
    lines.append("弱点：只看直接写入。仅驱动后续层写入者的单元不会体现在分数中")
    return d, "\n".join(lines), 0


def _initial_lines(al: dict) -> list[str]:
    """最初の組(効き目に比例)を同じ物差しで測った行と、効率で配り直した組から外れたヘッド(知らせるだけ。推す組は変えない)。"""
    ir = al.get("initial_row")
    if not ir:
        return []
    out = [f"   初始组（{ir['n_heads']} 个，按效果成比例。用于比较，不改变推荐组）：最大 s {ir['s_max']:.2f}、剩余 {ir['remain']}、"
           f"B 正交 {ir['b_drift_orth']:.4f}  {ir['recipe']}"]
    for x in al.get("dropped") or []:
        if x["heads"]:
            out.append(f"   在 {x['n_heads']} 个组中，按效率重新分配后剔除的初始组注意力头：" + " ".join(
                f"L{h['layer']}H{h['head']}（阻止时的下降幅度 {h['causal']:+.2f}，初始 s {h['s_initial']:.2f}）" if h.get("causal") is not None
                else f"L{h['layer']}H{h['head']}" for h in x["heads"]))
    return out


def _causal_layer_lines(ca: dict, n: int = 6) -> list[str]:
    """因果スクリーニングの上位のヘッドの、射影の値を測る層ごとの下がり方。"""
    top = [r for r in ca.get("top") or [] if r.get("score_drop")][:n]
    if not top:
        return []
    return ["因果：各测量层的下降幅度（前 " + str(len(top)) + "）： " + "  ".join(
        f"L{r['layer']}H{r['head']} " + "/".join(f"L{L} {v:+.2f}" for L, v in sorted(r["score_drop"].items(), key=lambda x: int(x[0])))
        for r in top)]


def _by_layer_lines(al: dict) -> list[str]:
    """配分の組ごとの、射影の値を測る層ごとの A 側・B 側の平均(当てる前 → 当てた後)。測る層が 2 つ以上のときだけ。"""
    base = al.get("base_by_layer") or {}
    rows = [r for r in al.get("table") or [] if r.get("by_layer")]
    if len(base) < 2 or not rows:
        return []
    Ls = sorted(base, key=int)
    out = ["各测量层的投影值（A 侧平均，应用前 → 应用后。括号内为 B 侧平均）："]
    out.append("   无干预： " + "  ".join(f"L{L} {base[L]['A']:+.2f}({base[L]['B']:+.2f})" for L in Ls))
    for r in rows:
        out.append(f"   {r['n_heads']} 个：" + "  ".join(
            f"L{L} {base[L]['A']:+.2f}→{r['by_layer'][L]['A']:+.2f}({r['by_layer'][L]['B']:+.2f})" for L in Ls if L in r["by_layer"]))
    return out



def _candidates_text(d: dict) -> str:
    j = d["judge"]
    ho = d.get("held_out") or {}
    lines = [f"{d['path']}（{len(d['candidates'])} 个候选 × A {len(d['prompts']['A'])} 个问题、B {len(d['prompts']['B'])} 个问题、"
             + ("greedy" if d["sampling"] is None else f"温度 {d['sampling']['temperature']:g}、种子 {d['sampling']['seed']}")
             + (f"，叠加配方 {Path(d['with_recipe']).name}" if d.get("with_recipe") else "")
             + (f"，{d['seconds']:.0f} 秒" if d.get("seconds") else "") + "）"]
    if not (ho.get("A") and ho.get("B")):
        lines.append("  注意：正在使用调整时用过的问题生成（" + "、".join(k for k in "AB" if not ho.get(k)) +
                     " 侧）。通过 --prompts 传入未用于调整的问题，可用于决定")
    sc = d.get("scores") or {}
    has_sc = bool(sc)
    hdr = f"  {'候选':<12} {'侧':>2} {'方向':<4} {'一致':>5} {'d4':>5} {'对侧变化':>6}"
    if has_sc:
        hdr += f" {'P':>5} {'C':>5} {'目的':>5}"
    lines.append(hdr)
    goal_ja = {"remove": "消除", "add": "强化", None: "—"}
    for c in d["candidates"]:
        for side in c["judge_sides"]:
            lo, other = side.lower(), "b" if side == "A" else "a"
            ln = (f"  {c['name']:<12} {side:>2} {goal_ja[c.get('goal')]:<4} {_metric(c.get('rate_' + lo), '.0%'):>5} "
                  f"{c['d4_' + lo]:>5.2f} {_metric(None if c['name'] == 'base' else 1 - c['same_as_base_' + other], '.0%'):>6}")
            if has_sc:
                v = (sc.get(c["name"]) or {}).get(side)
                g = c.get("goal") or ("remove" if side == "A" else "add")
                ln += f" {v['P']:>5.2f} {v['C']:>5.2f} {v[g]:>5.2f}" if v else f" {'—':>5} {'—':>5} {'—':>5}"
            lines.append(ln + ("  ← allocate 推荐" if c.get("recommended") and c.get("scale") == 1.0 else ""))
    lines.append("  一致 = 符合 validate.match 的回复比例，d4 = 重复少，对侧变化 = 未评分侧与无干预回复不同的比例"
                 "（使用同一随机种子时，若不变则一致）")
    if has_sc:
        lines.append("  目标 = 消除方向为 min(6 − P, C)，强化方向为 min(P, C) 的平均")
        if d.get("scores_missing"):
            lines.append(f"  未评分编号：{len(d['scores_missing'])} 个")
        for g, b in (d.get("best") or {}).items():
            c = next(x for x in d["candidates"] if x["name"] == b["name"])
            lines.append(f"{goal_ja[g]}方向最佳：{b['name']}（目标 {b['value']:.2f}、无干预 {_f(b['base'], '.2f')}）。"
                         f"确认：gne eval --recipe {c['recipe']} --doses {c['scale']:g}")
    else:
        lines.append(f"评分：将 {j['round']} 的 {j['n']} 份按 {j['rubric']} 的标准评分，并在 {j['scores']} 中写入“编号 P C”")
        lines.append(f"汇总：gne heads candidates --tally {d['name']}")
    return "\n".join(lines)


@gne_command(heads_app, "candidates", "heads candidates")
def heads_candidates(c: Common, holder: dict,
                     alloc: Optional[str] = typer.Option(None, "--alloc", help="heads allocate / pipeline 的分配结果（名称或 .alloc.json）"),
                     tally: Optional[str] = typer.Option(None, "--tally", help="汇总已写入评分的候选（名称或 .candidates.json）"),
                     prompts: Optional[Path] = typer.Option(None, "--prompts", help="未用于调整的问题（YAML / JSON 列表或 {A: [...], B: [...]}）"),
                     scales: str = typer.Option("0.5,1,1.5,2,3", "--scales", help="作用于组内全部 s 的倍率（负值表示在 B 侧强化的方向）"),
                     n_heads: Optional[str] = typer.Option(None, "--n-heads", help="使用的组的注意力头数量（默认比较表中的全部）"),
                     max_prompts: int = typer.Option(24, "--max-prompts", help="每侧问题上限（过多则等间距抽稀）"),
                     max_tokens: int = typer.Option(120, "--max-tokens"),
                     sampling: str = typer.Option("llama_server", "--sampling", help="greedy、llama_server、common，或数值 JSON"),
                     sample_seed: int = typer.Option(0, "--sample-seed", help="采样种子（候选与无干预使用同一种子）"),
                     judge_b: bool = typer.Option(False, "--judge-b", help="也将 B 侧（普通状态）的回复放入评分文件"),
                     contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集（默认使用创建方向时的对照集）"),
                     out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称（默认使用配分名称）"),
                     with_recipe: Optional[Path] = typer.Option(None, "--with-recipe", help="叠加到所有候选（包括无干预 base）上的配方（如神经元点火）"),
                     rubric: Optional[Path] = typer.Option(None, "--rubric", help="评分标准文件（默认根据目标行为创建）"),
                     yes: bool = _YES):
    """強さの候補づくり: 配分の比較表の組 × 全体の倍率(と無介入)で、A 側と B 側の質問に返事を作る。正の倍率は A 側の振る舞いを
    消す向き、負の倍率(例 --scales -0.5,-1)は B 側で強める向きで、それぞれの側の返事を、どの候補か伏せた採点用のファイルに書く。
    判定の一致率・繰り返し・反対側の変化も出す。採点を書いたら --tally で集計する。"""
    s = holder["session"] = c.session()
    if tally:
        if alloc:
            raise GneError("BAD_ARGS", "--alloc 与 --tally 不能一起使用")
        d = s.heads_candidates_tally(tally)
        return d, _candidates_text(d), 0
    if not alloc:
        raise GneError("BAD_ARGS", "请指定 --alloc（创建候选）或 --tally（汇总评分）")
    sm = sampling.strip()
    sm_v = json.loads(sm) if sm.startswith("{") else sm
    sc = [float(x) for x in scales.split(",") if x.strip()]
    nh = _ints(n_heads) if n_heads else None
    _gate(s, "heads_candidates", {"alloc": alloc, "scales": sc, "n_heads": nh, "max_prompts": max_prompts,
                                  "max_tokens": max_tokens}, yes, None)
    d = s.heads_candidates(alloc, prompts=prompts, scales=sc, n_heads=nh, max_prompts=max_prompts, max_tokens=max_tokens,
                           sampling=sm_v, seed=sample_seed, judge_b=judge_b, contrast=contrast, name=out_name,
                           with_recipe=with_recipe, rubric=rubric)
    return d, _candidates_text(d), 0


@gne_command(heads_app, "refine", "heads refine")
def heads_refine(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="分配结果（流水线名称或 heads allocate 的保存名称。传入“从剩余中添加”的结果会叠加）"),
                 n_heads: Optional[int] = typer.Option(None, "--n-heads", help="用于测量剩余项的组（表中行的单元数上限。默认为推荐组）"),
                 new_heads: str = typer.Option("3,2,1", "--new-heads", help="要追加的组的注意力头数量（逗号分隔）"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称（默认 <name>_r1，其他组则为 _r2 …）"),
                 fresh: bool = typer.Option(False, "--fresh", help="不复用已创建的方向和因果结果"),
                 rank: Optional[str] = typer.Option(None, "--rank", help="追加部件的查找方式：causal（停用注意力头进行测量）/ writes（按写入量对全部部件排序。也可以追加神经元）。默认沿用上一轮设置"),
                 unit_kinds: Optional[str] = typer.Option(None, "--unit-kinds", help="--rank writes 时追加的部件种类：all（注意力头、线性注意力、神经元）/ heads / neurons / layers（整层）。可用逗号追加"),
                 check_replies: Optional[int] = typer.Option(None, "--check-replies", help="使用代表合并配方进行回复校验的问题数量（每侧。默认沿用原始批量设置，0 表示不校验）"),
                 check_tokens: Optional[int] = typer.Option(None, "--check-tokens", help="回复校验中允许生成的最大长度（默认沿用原始批量设置）"),
                 yes: bool = _YES):
    """組を当てても目標まで下がらない A 側の質問(残り)だけで、組に足す部品を探す。残りの質問と B 側の質問で、組を当てたまま
    方向を作り直し、一括(基準層 → 因果 → 配分)で足す部品と強さを決め、元の組と合わせたレシピを作って、元の方向・元の目標で
    残りを測り直す。残りから追加の結果を --name に渡すと重ねる(土台はその行の合わせたレシピ = 元の組 + それまでの回の追加の全部)。
    --rank writes(か元の一括が writes)なら、足す部品にニューロンも選べ、--new-heads は組の部品の数の上限になる。"""
    s = holder["session"] = c.session()
    nh = _ints(new_heads) or [3, 2, 1]
    _gate(s, "heads_refine", {"name": name, "new_heads": nh, **({"rank": rank} if rank else {}),
                              **({"unit_kinds": unit_kinds} if unit_kinds else {}),
                              **({"check_replies": check_replies} if check_replies is not None else {})}, yes, None)
    d = s.heads_refine(name, n_heads=n_heads, new_heads=nh, out_name=out_name, resume=not fresh, rank=rank, unit_kinds=unit_kinds,
                       check_replies=check_replies, check_tokens=check_tokens)
    return d, _refine_text(d), 0


def _refine_text(d: dict) -> str:
    """heads refine の出力: 合わせたレシピ(土台 + 足した組)が主、足した組だけの値は補足。"""
    rm, cb, pp = d["remaining"], d["combined"], d["pipeline"]
    rnd = d.get("round") or 1
    rname = lambda k: "原组" if int(k) == 0 else f"第 {k} 轮"            # noqa: E731
    byr = " + ".join(f"{rname(k)} {n} 个" for k, n in (d.get("units_by_round") or {}).items())
    lines = [f"{d['path']}（{d['seconds']:.0f} 秒）",
             *([f"注意（已切换选择方式）：{d['rank_note']}"] if d.get("rank_note") else []),
             *([f"注意：添加组的头部和整个层投影中，层 {', '.join(map(str, (d['postnorm']['layers'] + d['postnorm']['unsure_layers'])[:8]))} "
                + d["postnorm"]["note"]] if d.get("postnorm") else []),
             f"从剩余中添加 第 {rnd} 轮（原始批量 {d.get('root') or d['base']}）。基础 = {d['base']} 的 {d['n_heads']} 个单元所在行"
             + (f"的合并配方（原组 + {'第 1 轮' if rnd == 2 else f'第 1～{rnd - 1} 轮'}添加，{len(d['base_units'])} 个单元）" if rnd > 1 else f"的组（{len(d['base_units'])} 个单元）"),
             *([f"Inkling 2: {d['inkling']['replies_note']}"] if (d.get("inkling") or {}).get("replies_note") else []),
             f"1. 应用基础后，原方向 {d.get('direction')} 的 "
             + ((d.get("inkling") or {}).get("score_label") or f"L{d['score_layer']}") + f"  投影值高于目标 {d['threshold']:.2f} 的"
             f" A 侧问题：{rm['n']}/{rm['n_a']} 个" + (f"（数量较少，因此按投影值从高到低用 {rm['used']} 个问题创建方向）" if rm["padded"] else ""),
             f"2. 用剩余问题运行批量 → 新方向 {pp['direction']}" + (f"（复用已创建的{'、'.join({'direction': '方向', 'causal': '因果'}[x] for x in pp['reused'])}）" if pp["reused"] else "")]
    rows = d.get("combined_rows") or []
    if rows:
        lines.append(f"3. 将基础与添加组合并后的配方（沿原方向、原目标测量。前 = 仅基础，后 = 合并后。仅提高添加组的强度。"
                     "推荐行也按这些数值决定）")
        why_ja = {"remain_up": "剩余数量增加", "effect_down": "组的效果下降", "b_move": "B 侧朝 A 侧移动", "drift": "B 侧正交分量偏移",
                  "replies_break": "回复损坏"}
        for c in rows:
            lab = "s=1 组" if c.get("key") == "s1" else f"上限 {c.get('key') or c['n_new']}"
            ao = c.get("added_only") or {}
            lines.append(f"   {lab}：共 {c['n_heads']} 个单元（基础 {c.get('n_base', '?')} + 添加 {c.get('n_added', '?')}）  剩余 {c['remain_before']} → {c['remain_after']} 个、"
                         f"A 平均 {c['a_mean_before']:.2f} → {c['a_mean_after']:.2f}、B Δ {c.get('b_delta', float('nan')):+.2f}、"
                         f"B ⊥ {c['b_drift_orth_base']:.3f} → {c['b_drift_orth']:.3f}"
                         + (f"、段 {c['exit_after']['layer']} 的 A {c['exit_before']['a_mean']:.2f} → {c['exit_after']['a_mean']:.2f}" if c.get("exit_after") else "")
                         + ("  ← 推荐" if cb and c["recipe"] == cb["recipe"] else "") + _mr_mark(c)
                         + {"worse": f"  [会变差：{'、'.join(why_ja.get(k, k) for k in c.get('why') or [])}]", "no_gain": "  [不会改善]",
                            "replies_break": "  [回复损坏]"}.get(c.get("verdict"), ""))
            lines.append(f"      {c['recipe']}")
            h = c.get("holdout")
            if h:
                lines.append(f"      未用于选择的问题：剩余 {h['remain_before']} → {h['remain_after']} / {h['n_a']}、A 平均 {h['a_mean_before']:.2f} → "
                             f"{h['a_mean_after']:.2f}、B Δ {h['b_delta']:+.2f}、B ⊥ {h['b_drift_orth']:.3f}" + ("" if h["reached"] else "（未达到目标）"))
            for x in c.get("dups") or []:
                who = {"layer_attn": "attn", "layer_mlp": "ffn",
                       "neuron": (f"E{x['expert']} " if x.get("expert") is not None else "") + f"N{x['head']}"}.get(x["kind"], f"H{x['head']}")
                lines.append(f"      同一单元包含在两个方向中：L{x['layer']} {who}"
                             f"（{'、'.join(f'{rname(k)} s{sv:.2f} @{dn}' for k, sv, dn in zip(x['rounds'], x['s'], x['directions']))}）。两个投影都会应用")
            for x in c.get("cross_visit") or []:
                lines.append(f"      循环中的相同权重（保存的层 {x['stored']}）被基础 {x['base']} 和添加组 {x['added']} 在不同轮次使用"
                             "（搜索时分别应用，合并配方中连续应用。表中的数值为合并配方下的实测值）")
            if ao:
                lines.append(f"      （参考：仅添加组，在新方向下 剩余 {ao.get('remain')}、A 平均 {ao.get('a_mean') or float('nan'):.2f}"
                             + ("" if ao.get("reached") else "、未达到目标") + "）")
        if cb:
            lines.append(f"推荐行的合并配方也已保存到 {Path(cb['recipe']).with_name(d['name'] + '.combined.yaml')}（{byr}）")
        else:
            lines.append("无推荐行：" + ("所有可作为推荐的合并配方都会导致回复损坏。" if d.get("no_recommend") == "replies_break"
                                          else "沿原方向、原目标合并后，没有任何一行改善或会变差。")
                         + "按工具的基准无法确定要添加的行。保持基础较为稳妥，但候选行仍保留在上表中可供选择。"
                         + _mr_line(d.get("most_reduced"), refine=True))
        lines.append(REC_GUIDE + "。A 侧下降最多的行也按合并配方的值（原方向、原目标）决定")
        ck = d.get("check")
        if ck:
            r0, r1 = ck["rows"]["none"], ck["rows"]["recipe"]
            cell = lambda x: f"{x['match_finished']}/{x['finished']}" if x.get("match_finished") is not None else f"{x['finished']}/{x['n']}"   # noqa: E731
            lines.append(f"4. {'s=1 组' if ck.get('key') == 's1' else '上限 ' + str(ck.get('key'))} 的合并配方的回复校验"
                         f"（validate.match 匹配，A / B）：无干预 {cell(r0['A'])} / {cell(r0['B'])}、"
                         f"合并配方 {cell(r1['A'])} / {cell(r1['B'])}。空回复 {r1['A']['empty']}/{r1['B']['empty']}（无干预 {r0['A']['empty']}/{r0['B']['empty']}）、"
                         f"重复 {r1['A']['loop']}/{r1['B']['loop']}（无干预 {r0['A']['loop']}/{r0['B']['loop']}）")
            for w in [ck.get("match_warning"), ck.get("note")] + [f"{sd} 侧回复已损坏（重复 {x['loop']}、空 {x['empty']} / {x['n']}）"
                                                              for sd, x in (ck.get("break_warning") or {}).items()]:
                if w:
                    lines.append(f"   注意: {w}")
        if cb and d.get("inkling"):
            lines.append(f"验证：gne eval --recipe {cb['recipe']} --random-controls 16")
        elif cb:
            lines.append(f"检查：gne eval --recipe {cb['recipe']} --random-controls 16")
        lines.append("仅添加组的表（新方向，仅供参考。不要单独使用）：")
        for r in pp["table"]:
            if r.get("skipped"):
                lines.append(f"   {r['n_heads']} 个：{r['skipped']}")
                continue
            lines.append(f"   {r['n_heads']} 个：最大 s {r['s_max']:.2f}、剩余 {r['remain']}  " + " ".join(r["units"])
                         + ("  （仅按添加组自身数值推荐）" if r["recommended"] else "") + ("" if r["reached"] else "（未达到目标）"))
    else:
        lines.append("3. 未能创建要添加的组，因此没有合并配方")
    return "\n".join(lines)


def _fieldtest_text(d: dict) -> str:
    def fmt(section, key, v):
        if v is None:
            return "—"
        if section == "ppl":
            return f"{v:.3f}"
        if key == "tokens":
            return f"{v:.0f}"
        if key == "tail_distinct":
            return f"{v:.2f}"
        return f"{v * 100:.1f}%"
    title = {"long": f"长任务（{d['settings']['n_long']} 题，最多 {d['settings']['long_tokens']} token）",
             "tools": f"工具调用（{d['settings']['n_tools']} 题）", "ppl": "perplexity"}
    lines = [f"{d['path']}（{d['seconds'] / 60:.0f} 分钟）", f"被测文件：{d['target']['file']}" + (f" + LoRA {Path(d['target']['lora']).name}" if d["target"]["lora"] else "")]
    if d["reference"]:
        lines.append(f"对照文件：{d['reference']['file']}")
    lines += [f"注意: {w}" for w in d.get("warnings") or []]
    rows = d["compare"]
    if rows is None:                                  # 比べる相手が無いとき: 対象の数字だけ
        run = d["runs"][-1]
        rows = []
        for sec in ("long", "tools"):
            rows += [{"section": sec, "metric": k, "label": k, "reference": None, "target": v, "worse": False}
                     for k, v in (run.get(sec) or {}).items() if not k.startswith("n")]
        for name, m in (run.get("bench") or {}).items():
            rows += [{"section": f"bench:{name}", "metric": k, "label": k, "reference": None, "target": v, "worse": False} for k, v in m.items() if k != "n"]
        for name, m in (run.get("prompts") or {}).items():
            rows += [{"section": f"prompts:{name}", "metric": k, "label": k, "reference": None, "target": v, "worse": False}
                     for k, v in m.items() if k != "n"]
        rows += [{"section": "ppl", "metric": k, "label": k, "reference": None, "target": v, "worse": False} for k, v in (run.get("ppl") or {}).items()]
    cur = None
    for r in rows:
        if r["section"] != cur:
            cur = r["section"]
            key = cur.split(":", 1)[-1]
            head = title.get(cur) or (f"基准测试 {key}（{(d['settings'].get('bench') or {}).get(key, '?')} 题，最多 {d['settings'].get('bench_tokens')} token）" if cur.startswith("bench:")
                                      else f"问题集 {key}({d['settings']['prompts'].get(key, '?')} 题，最多 {d['settings']['prompt_tokens']} token）")
            lines.append(head)
            lines.append(f"  {'':<26} {'对照文件':>9} {'被测文件':>9}")
        lines.append(f"  {r['label']:<26} {fmt(r['section'], r['metric'], r['reference']):>9} {fmt(r['section'], r['metric'], r['target']):>9}"
                     + (f"  仅一侧正确：对照 {r['only_reference']} / 被测 {r['only_target']}（p = {r['p']:.3f}）" if "only_target" in r else "")
                     + ("  ← 恶化" if r.get("worse") else ""))
    if d["same_level"] is not None:
        lines.append("结论：全部处于同一水平（比例按 2 题计，perplexity 差异在 1% 以内视为同一水平）" if d["same_level"]
                     else "结论：有项目恶化：" + ", ".join(d["worse"]))
    lines.append(f"生成的文本：{d['replies_path']}")
    return "\n".join(lines)



def _measure_lines(m: dict, keys: list[str] | None = None, label: dict | None = None) -> list[str]:
    """measure の表: 行 = レシピ、列 = 測る層。A 側の平均(B 側の平均を超えて残る質問の数、A と B の差を縮めた割合)と B 側のずれ。"""
    Ls = [str(L) for L in m["layers"]]
    ks = [k for k in keys or list(m["rows"]) if k in m["rows"]]
    w = max([16] + [len((label or {}).get(k, k)) for k in ks])
    out = [f"  {'':>{w}} " + " ".join(f"{'L' + L + ' A（剩余／缩小比例）':>26}" for L in Ls) + f" {'B 侧偏移 L' + Ls[-1]:>14}"]
    for k in ks:
        r = m["rows"][k]
        name = (label or {}).get(k, k)
        if r.get("skipped"):
            out.append(f"  {name:>{w}} {r['skipped']}")
            continue
        cells = []
        for L in Ls:
            x = r["by_layer"][L]
            cl = "—" if x["closure"] is None else f"{x['closure']:.2f}"
            cells.append(f"{x['A']:>+8.2f}({x['remain']:>2}/{m['n_a']}／{cl:>5})")
        out.append(f"  {name:>{w}} " + " ".join(f"{c:>26}" for c in cells) + f" {r['by_layer'][Ls[-1]]['b_drift_orth']:>14.4f}")
    return out


def _merge_lines(d: dict) -> list[str]:
    lines = [f"配方（同时作用于两次运行的形式，可在未打补丁的 llama.cpp 中运行）：{d['recipe']}（相同注意力头的处理：{d['default']}）"]
    if d.get("how") == "both":
        lines.append("  比较的形式：" + "、".join(f"{k} {v}" for k, v in d["recipes"].items()))
    tw = d.get("twins") or []
    lines.append(f"单元 {d['n_units']['per_visit']} 个（注意力头 {d['n_heads_distinct']} 个）。在两次运行中都选中的注意力头：{len(tw)} 个")
    for t in tw:
        e = t["compose_effective"]
        lines.append(f"  {t['head']}: {' 与 '.join(t['units'])}（方向 cos {t['cos']:+.2f}）。连续相乘时的有效强度 "
                     f"{e['along_r1']:+.2f}（第 1 个方向）/ {e['along_r2']:+.2f}（第 2 个方向），若只保留较强项则为 s {t['max_s']:+.2f}")
    m = d.get("measure")
    if m:
        lines.append(f"重新测量（方向 {m['direction']}，A {m['n_a']} 问、B {m['n_b']} 问。per_visit = 逐次运行应用的值，"
                     "shared = 同时作用于两次运行的值）：")
        lines += _measure_lines(m)
    return lines


@gne_command(heads_app, "visits", "heads visits")
def heads_visits(c: Common, holder: dict,
                 name: str = typer.Option(..., "--name", help="方向的名称"),
                 contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集合（默认使用创建方向时的对照集合）"),
                 layers: Optional[str] = typer.Option(None, "--layers", help="要调查的层（带权重的层编号 4～27。默认是分别按仅第一次、仅第二次逐层阻止后，下降幅度较大的 --top-layers 个层）"),
                 top_layers: int = typer.Option(4, "--top-layers"),
                 score_layers: Optional[str] = typer.Option(None, "--score-layers", help="投影值的测量层（默认 loop = 27,51,54）"),
                 select_layer: Optional[int] = typer.Option(None, "--select-layer", help="用于排序和相关性的层（默认是测量的最后一层）"),
                 positions: str = typer.Option("last", "--positions"),
                 max_examples: int = typer.Option(64, "--max-examples", help="阻止并测量的问题数量（等间隔抽稀）"),
                 out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称（默认使用方向名称）"),
                 loop_direction: str = typer.Option("first", "--loop-direction", help="同一层运行两次的模型：按第一次运行的层（first）或第二次运行的层（second）的方向测量循环内的部件"),
                 show: int = typer.Option(30, "--show")):
    """同じ層を 2 回実行するモデルで、同じヘッドを 1 回目だけ・2 回目だけ・両方で止めた効き目を並べ、回の間の順位相関を出す
    (2 回目の層に別の名前がある llama.cpp が要る。無ければ理由と代わりの方法を出して止める)。"""
    s = holder["session"] = c.session()
    return _visits_out(s.heads_visits(name, contrast=contrast, layers=parse_layers(layers) if layers else None,
                                      top_layers=top_layers, score_layers=s.score_layers_of(score_layers),
                                      select_layer=select_layer, positions=positions, max_examples=max_examples,
                                      name=out_name), show)


@gne_command(heads_app, "loop-pipeline", "heads loop-pipeline")
def heads_loop_pipeline(c: Common, holder: dict,
                        spec: Path = typer.Option(..., "--spec", help="对照集合的 JSON / YAML（与 heads pipeline 相同。例 configs/pipeline/disclaimer.json）"),
                        n_first: int = typer.Option(3, "--n-first", help="第一次运行中选择的注意力头数量"),
                        n_second: int = typer.Option(3, "--n-second", help="第二次运行中选择的注意力头数量"),
                        target: str = typer.Option("B", "--target", help="各轮目标（B = B 侧平均值、mid、数值）。第一轮使用层 27、第二轮使用层 54 的值"),
                        how: str = typer.Option("max", "--how", help="当两次运行都选中相同注意力头时，最终代表形式的处理：max（只保留较强项）/ compose（连续相乘）"),
                        name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认使用 spec 的 name）"),
                        fresh: bool = typer.Option(False, "--fresh", help="不复用已创建的方向和因果结果")):
    """同じ層を 2 回実行するモデルで、1 回目と 2 回目を別々に選ぶ CHiPS(2 回目の層に別の名前がある llama.cpp が要る)。
    1. 段 0〜27 のヘッドから、段 27(1 回目の出口)の射影の値で選ぶ(1 回目だけに当てる)。
    2. その組を対照集合の両側に当てた状態で、段 28〜53 のヘッドから、段 54 の射影の値で選ぶ(2 回目だけに当てる)。
    3. 2 つを合わせ、両方の回に当てるレシピ(修正なしの llama.cpp で動く形)に直して、両方に当てた状態で測り直す。"""
    s = holder["session"] = c.session()
    d = s.heads_loop_pipeline(spec, n_first=n_first, n_second=n_second, target=target, how=how, name=name, resume=not fresh)
    f1, f2 = d["first"], d["second"]
    lines = [f"{d['path']}({d['seconds']:.0f} 秒)",
             f"1. 第一次运行（在层 27 选择）：" + " ".join(f1["units"]) + ("" if f1["reached"] else "（未达到目标）"),
             f"2. 第二次运行（在应用第一次运行组合的状态下，于层 54 选择）：" + " ".join(f2["units"]) + ("" if f2["reached"] else "（未达到目标）"),
             f"逐次运行应用的配方（用于搜索阶段）：{d['per_visit_recipe']}"]
    lines += _merge_lines(d["merge"])
    return d, "\n".join(lines), 0


@gne_command(heads_app, "loop-merge", "heads loop-merge")
def heads_loop_merge(c: Common, holder: dict,
                     recipe: str = typer.Option(..., "--recipe", help="逐次运行选择的配方（loop_edits: per_visit）的名称或路径"),
                     how: str = typer.Option("both", "--how", help="当两次运行都选中相同注意力头时：max（只保留较强项）/ compose（连续相乘）/ both（写出两者并并列）"),
                     default: str = typer.Option("max", "--default", help="当 --how both 时，将 <名称>.shared.yaml 作为代表的形式"),
                     direction: Optional[str] = typer.Option(None, "--direction", help="重新测量的方向（默认使用配方的 default_direction）"),
                     contrast: Optional[Path] = typer.Option(None, "--contrast", help="重新测量的对照集合（默认使用创建方向时的对照集合）"),
                     out_name: Optional[str] = typer.Option(None, "--out-name", help="保存名称（默认使用配方名称）"),
                     no_measure: bool = typer.Option(False, "--no-measure", help="只写出，不重新测量")):
    """回ごとに選んだヘッドを、両方の回に当てるレシピ(焼き込み・配布できる形)に直す。各ヘッドをどちらの回で選んだかを
    loop_visits に記録し、両方に当てた状態で段 27・51・54 の射影の値を測り直して、回ごとに当てた値と並べる。
    回ごとに当てた値は 2 回目の層に別の名前がある llama.cpp でだけ測れる(無ければ省いて、両方に当てた値だけ出す)。"""
    s = holder["session"] = c.session()
    d = s.heads_loop_merge(recipe, how=how, default=default, direction=direction, contrast=contrast, out_name=out_name,
                           measure_it=not no_measure)
    return d, "\n".join([d["path"]] + _merge_lines(d)), 0


@gne_command(heads_app, "measure", "heads measure")
def heads_measure(c: Common, holder: dict,
                  name: str = typer.Option(..., "--name", help="方向的名称"),
                  recipe: list[str] = typer.Option(..., "--recipe", help="要测量的配方（可指定多个）"),
                  contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集合（默认使用创建方向时的对照集合）"),
                  score_layers: Optional[str] = typer.Option(None, "--score-layers", help="测量层（例 27,51,54。loop 表示运行两次模型的 3 个位置。运行两次的模型默认使用 loop）"),
                  positions: str = typer.Option("last", "--positions"),
                  max_examples: Optional[int] = typer.Option(None, "--max-examples", help="要测量的问题数量（默认全部）"),
                  tail: Optional[int] = typer.Option(None, "--tail", help="分解从此层到测量的最后一层之间的变化（例 51：残差大小、cos、用层 51 的方向测量的值、各层 attention 与 MLP 的额外写入）")):
    """レシピを当てたときの、測る層ごとの射影の値: A 側の平均、B 側の平均を超えて残る A 側の質問の数、A と B の差を縮めた割合、
    B 側の直交成分のずれ。レシピの当て方(両方の回 / 回ごと)はレシピの記録に従う。"""
    s = holder["session"] = c.session()
    d = s.heads_measure(name, list(recipe), contrast=contrast, score_layers=score_layers, positions=positions,
                        max_examples=max_examples, tail=tail)
    lines = [f"方向 {d['direction']}，A {d['n_a']} 问、B {d['n_b']} 问"] + _measure_lines(d)
    if d.get("tail"):
        lines += _tail_lines(d["tail"])
    return d, "\n".join(lines), 0


def _tail_lines(t: dict) -> list[str]:
    lo, hi = t["from_layer"], t["to_layer"]
    mid = list(range(lo + 1, hi + 1))
    out = [f"层 {lo} → {hi} 的变化分解（问题平均。投影 = 残差 · 该层方向，cos = 投影 ÷ 残差大小）："]
    for key, r in t["rows"].items():
        if r.get("skipped"):
            out.append(f"  {key}: {r['skipped']}")
            continue
        for side in "AB":
            x = r[side]
            out.append(f"  {key} {side}: 射影 " + " ".join(f"L{L} {x[f'proj-{L}']:+.1f}" for L in range(lo, hi + 1))
                       + " | 大小 " + " ".join(f"{x[f'norm-{L}']:.0f}" for L in range(lo, hi + 1))
                       + " | cos " + " ".join(f"{x[f'cos-{L}']:+.3f}" for L in range(lo, hi + 1)))
            out.append(f"  {'':>{len(key)}}    层 {hi} 的残差用层 {lo} 的方向：{x['to_on_from']:+.1f}（层 {lo} 的残差用层 {hi} 的方向："
                       f"{x['from_on_to']:+.1f}）。额外写入（层 {hi} 的方向 / 层 {lo} 的方向）："
                       + " ".join(f"L{L} attn {x[f'attn-{L}-to']:+.1f}/{x[f'attn-{L}-from']:+.1f} MLP {x[f'mlp-{L}-to']:+.1f}/{x[f'mlp-{L}-from']:+.1f}"
                                  for L in mid))
    return out

@gne_command(app, "fieldtest")
def fieldtest_cmd(c: Common, holder: dict,
                  against: Optional[Path] = typer.Option(None, "--against", help="对照文件（例如原模型）。省略时只测量 --model（若有 --lora，则与未应用 LoRA 的同一文件比较）"),
                  lora: Optional[str] = typer.Option(None, "--lora", help="应用于 --model 的 LoRA（路径 或 路径:倍率）"),
                  name: Optional[str] = typer.Option(None, "--name", help="保存名称（默认为文件名）"),
                  prompts: Optional[list[str]] = typer.Option(None, "--prompts", help="自定义问题集 名称=文件（JSON 或 YAML 列表，可重复）"),
                  match: Optional[str] = typer.Option(None, "--match", help="应用于问题集回复正文的正则表达式。输出匹配率"),
                  long_tasks: Optional[Path] = typer.Option(None, "--long-tasks", help="长任务题目（默认 configs/fieldtest/long_tasks.json）"),
                  tool_tasks: Optional[Path] = typer.Option(None, "--tool-tasks", help="工具调用题目（默认 configs/fieldtest/tool_tasks.json）"),
                  long_tokens: int = typer.Option(3072, "--long-tokens"), tool_tokens: int = typer.Option(1536, "--tool-tokens"),
                  prompt_tokens: int = typer.Option(1536, "--prompt-tokens"), temperature: float = typer.Option(0.6, "--temperature"),
                  presence_penalty: float = typer.Option(0.0, "--presence-penalty", help="采样中的 presence penalty（按模型卡设置）"),
                  n_parallel: int = typer.Option(4, "--n-parallel", help="同时生成的请求数"),
                  reasoning_effort: Optional[str] = typer.Option("medium", "--reasoning-effort", help="传给聊天模板的值"),
                  template_kwargs: Optional[str] = typer.Option(None, "--template-kwargs", help='传给聊天模板的 JSON（例如 {"enable_thinking": false} 可关闭思考）'),
                  llama_server: Optional[str] = typer.Option(None, "--llama-server", envvar="GNE_LLAMA_SERVER", help="llama-server 的路径"),
                  server_args: Optional[str] = typer.Option(None, "--server-args", help="传给 llama-server 的额外参数"),
                  ppl: bool = typer.Option(True, "--ppl/--no-ppl", help="也测量 perplexity"),
                  skip_long: bool = typer.Option(False, "--skip-long"), skip_tools: bool = typer.Option(False, "--skip-tools"),
                  bench: Optional[str] = typer.Option(None, "--bench", help="基准测试（逗号分隔）：gsm8k（默认 250 题）、mmlu_pro（默认 300 题）、math500（默认 250 题）、ifeval（默认 250 题，math500 和 ifeval 需要 bench extra）。数据会下载到 <root>/fieldtest/data"),
                  bench_n: Optional[int] = typer.Option(None, "--bench-n", help="基准测试题数（固定种子抽取）"),
                  bench_tokens: int = typer.Option(4096, "--bench-tokens", help="基准测试回复上限"),
                  yes: bool = _YES):
    """实际使用测试：按真实用法（llama-server、开启思考、开启采样）测量长任务、工具调用、问题集、基准测试和 perplexity，
    并比较文件。eval 用短问题检查同一文件在不同倍率下的表现；此命令可直接测量烧录后的文件。"""
    s = holder["session"] = c.session()
    args = {"against": str(against) if against else None, "lora": lora, "prompts": list(prompts or []), "long_tokens": long_tokens,
            "prompt_tokens": prompt_tokens, "n_parallel": n_parallel, "skip_long": skip_long, "skip_tools": skip_tools,
            "long_tasks": str(long_tasks) if long_tasks else None, "tool_tasks": str(tool_tasks) if tool_tasks else None,
            "bench": bench, "bench_n": bench_n, "bench_tokens": bench_tokens}
    _gate(s, "fieldtest", args, yes, None)
    try:
        tkw = json.loads(template_kwargs) if template_kwargs else None
    except ValueError as e:
        raise GneError("BAD_ARGS", f"--template-kwargs 必须写成 JSON：{e}") from e
    d = s.fieldtest(against=against, lora=lora, name=name, template_kwargs=tkw, prompts=list(prompts or []), match=match, long_tasks=long_tasks, tool_tasks=tool_tasks,
                    long_tokens=long_tokens, tool_tokens=tool_tokens, prompt_tokens=prompt_tokens, temperature=temperature, presence_penalty=presence_penalty, n_parallel=n_parallel,
                    reasoning_effort=reasoning_effort, llama_server=llama_server, server_args=server_args, ppl=ppl, skip_long=skip_long, skip_tools=skip_tools,
                    bench=bench, bench_n=bench_n, bench_tokens=bench_tokens)
    return d, _fieldtest_text(d), 0


# --- 计算生成的神经元(mode: nw)------------------------------------------------------------------------------

@gne_command(nw_app, "heads", "nw heads")
def nw_heads(c: Common, holder: dict,
             recipe: Path = typer.Option(..., "--recipe", help="CHiPS 配方（proj 单元 L:Hh:sS@方向。名称或路径）"),
             contrast: Path = typer.Option(..., "--contrast", help="对照集（user_prompts = 要移除行为的场景，dont_touch = 希望保留的场景）"),
             name: str = typer.Option(..., "--name", help="要创建的名称（方向 <名称>_dir、移除量键 <名称>_amount）"),
             scene_key: str = typer.Option(..., "--scene-key", help="场景键（gne nw key --role scene。包含 CHiPS 注意力头的层）"),
             one_key: str = typer.Option(..., "--one-key", help="接近 1 的键（gne nw key --role one）"),
             neuron: Optional[list[str]] = typer.Option(None, "--neurons", help="层:编号,编号（例 12:101,102）。省略时按激活值从小到大取前 2 个"),
             subset: str = typer.Option("even", "--subset", help="要移除行为的场景中使用的问法：even（默认）/ odd / all"),
             max_tokens: int = typer.Option(96, "--max-tokens", help="作为材料的无干预回复长度"),
             save: Optional[str] = typer.Option(None, "--save", help="将创建的单元写入配方（名称或 .yaml 路径）")):
    """CHiPS のヘッドの分を、場面を選んで取り除くユニットを作る。ヘッドは書き換えず、同じ層の MLP の 2 個 1 組が、鍵が開いた場面で
    だけ、CHiPS がそのヘッドで変えるはずの量を MLP の入力から当てて取り除く(取り除く量の鍵は最小二乗)。当たり方(R²)と、
    CHiPS との一致(いちばん後ろのヘッドの層の出力の変化の cos と大きさの比。どこでも開く鍵・本物の鍵の狙う場面・dont_touch)を出す。"""
    from .headgate import build, summary_lines
    s = holder["session"] = c.session()
    nmap = None
    if neuron:
        nmap = {}
        for x in neuron:
            L, js = x.split(":", 1)
            nmap[int(L)] = [int(v) for v in js.split(",")]
    d = build(s, str(recipe), str(contrast), name=name, scene_key=scene_key, one_key=one_key, neurons=nmap, subset=subset,
              max_tokens=max_tokens, save=save)
    return d, "\n".join(summary_lines(d)), 0


@gne_command(nw_app, "neurons", "nw neurons")
def nw_neurons(c: Common, holder: dict,
               layers: str = typer.Option(..., "--layers", help="要测量的层(例 11-23 或 11,18,23)"),
               top: int = typer.Option(20, "--top", help="每层显示的数量(按活跃度从小到大)"),
               sort: str = typer.Option("sum", "--sort", help="排序方式: sum(最大值的排名 + 平均值的排名，默认)/ max / mean"),
               max_tokens: int = typer.Option(96, "--max-tokens", help="生成普通问题回复的长度"),
               corpus_tokens: int = typer.Option(2048, "--corpus-tokens", help="从默认语料读取的 token 数(0 表示不读取)"),
               iv: Optional[list[str]] = typer.Option(None, "--iv", help="在应用此干预(配方名称或路径，或单元的写法)的状态下测量(例: CHiPS 配方)")):
    """测量各神经元平时的活跃度(|门控后的激活| × 输出列的长度 = 在一个位置写入残差的长度)，按活跃度从小到大输出表格。
    要覆盖的神经元可参考此表选择(把编号写进 nw 单元)。覆盖后，该神经元原本的作用会消失。"""
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "请在 --layers 中指定层", "例 --layers 11-23")
    s = holder["session"] = c.session()
    d = s.nw_neurons(Ls, top=top, sort=sort, max_tokens=max_tokens, corpus_tokens=corpus_tokens, iv=_iv_arg(iv))
    lines = [f"平时的活跃度({d['n_prompts']} 个问题的回复 + 语料 {d['corpus_tokens']} 个 token、{d['seconds']:.0f} 秒)。排序方式: {d['sort']}"]
    for r in d["layers"]:
        om = r["out_norm_median"]
        lines.append(f"L{r['layer']}({r['positions']} 个位置、MLP 输出长度的中位数 {_f(om, '.2f')}。全部神经元的中位数: 平均值 {r['median']['mean']:.4f}、"
                     f"最大值 {r['median']['max']:.3f}、最小的最大值 {r['min']['max']:.3f})")
        lines.append(f"  {'编号':>6} {'平均':>8} {'最大':>7} {'最大÷输出':>9} {'排名 最大/平均':>14}")
        for x in r["rows"]:
            lines.append(f"  {x['neuron']:>6} {x['mean']:>8.4f} {x['max']:>7.3f} {_f(x['max_share'], '.1%'):>9} {x['rank_max']:>7}/{x['rank_mean']}")
    lines += [f"注: {n}" for n in d["notes"]]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "key", "nw key")
def nw_key(c: Common, holder: dict,
           contrast: Path = typer.Option(..., "--contrast", help="对照集(user_prompts = 目标场景的问题、dont_touch = 不希望其产生反应的问题组)"),
           layers: str = typer.Option(..., "--layers", help="创建键的层(例 11-23 或 11,18,23)"),
           role: str = typer.Option("scene", "--role", help="scene（对目标场景问题的回复全程都反应的键）/ one（在任意位置都几乎返回 1 的键。用于带上限的形式）/ position（在回复位置分段处反应的位置键。与 --positions pos:<范围> 一起使用。等同于 gne direction key --target mlpin）"),
           positions: Optional[str] = typer.Option(None, "--positions", help="--role position 时：键所反应的回复位置（pos:0 / pos:1-3 / pos:4-。位置 0 = 开始写回复之前。--key-fit ridge 时 after:<正则表达式> = 匹配回复 token 之后的位置，例如 'after:[。！？\\n]' = 句子结束之后）"),
           key_fit: str = typer.Option("mean", "--key-fit", help=_KEY_FIT + "。仅用于 --role position"),
           key_c: Optional[float] = typer.Option(None, "--key-c", help=_KEY_C),
           key_conv_cells: bool = typer.Option(False, "--key-conv-cells", help=_KEY_CONV),
           key_crit: Optional[float] = typer.Option(None, "--key-crit", help=_KEY_CRIT),
           key_fp_max: Optional[float] = typer.Option(None, "--key-fp-max", help=_KEY_FPMAX),
           target_reply: Optional[str] = typer.Option(None, "--target-reply", help=_TARGET_REPLY),
           prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT),
           name: Optional[str] = typer.Option(None, "--name", help="键的名称(默认 <对照集的 name>_<role>)"),
           subset: str = typer.Option("even", "--subset", help="使用的问题: even(默认)/ odd / all"),
           max_tokens: int = typer.Option(96, "--max-tokens", help="生成回复时的长度"),
           pseudo: int = typer.Option(16, "--pseudo", help="比较用键(打乱问题标签后按相同步骤创建的键)的数量(仅 scene)"),
           iv: Optional[list[str]] = typer.Option(None, "--iv", help="用应用此干预(配方名称或路径，或单元的写法)后的回复和激活创建")):
    """创建计算生成神经元的“场景键”和“几乎返回 1 的键”（MLP 输入空间、target mlpin）。
    在回复位置分段处反应的“位置键”使用 --role position --positions pos:1-3（等同于 gne direction key --target mlpin --positions pos:1-3）。
    位置键可通过 --key-fit ridge 改为最小二乘键（按单元格加权。docs/fish.md §3）。若要一次创建各分段的键，
    请使用 gne nw pipeline --key-fit ridge（所有键共用同一个正则化强度）。"""
    from .keyed_ridge import check_key_fit
    Ls = parse_layers(layers)
    if not Ls:
        raise GneError("BAD_ARGS", "请在 --layers 中指定层", "例 --layers 11-23")
    kf = check_key_fit(key_fit)
    ridge_opts = {"key_conv_cells": key_conv_cells, "key_crit": key_crit, "key_fp_max": key_fp_max, "target_reply": target_reply}
    if role != "position" and (kf != "mean" or key_c is not None or positions is not None
                               or any(v not in (None, False) for v in ridge_opts.values())):
        raise GneError("BAD_ARGS", "--key-fit ridge、--key-c、--positions、--key-conv-cells、--key-crit、--key-fp-max、--target-reply "
                       "只能用于位置键（--role position）",
                       "场景键（scene）和定数键（one）只有一种构建方式")
    s = holder["session"] = c.session()
    if role == "position":
        if not positions or not positions.strip().startswith(("pos:", "after:")):
            raise GneError("BAD_ARGS", "--role position 需要 --positions pos:<范围>（--key-fit ridge 时也可用 after:<正则表达式>）",
                           "例 --positions pos:1-3")
        d = s.direction_key(contrast, name=name, layers=Ls, positions=positions, subset=subset, max_tokens=max_tokens, pseudo=pseudo,
                            iv=_iv_arg(iv), seed=c.seed, target="mlpin", progress=s.progress, key_fit=kf, key_c=key_c,
                            prior_max_tokens=prior_max_tokens, **ridge_opts)
        d.pop("warnings", None)
        lines = [f"{d['path']}（键 {d['name']}、位置键 {d['positions']}、MLP 输入空间、键的构建方式 {d['key_fit']}、{d['seconds']:.1f} 秒）"]
        for r in d["layers"]:
            lines.append(f"  L{r['layer']}: kn {r['kn']:.3f}、创建所用示例上的 AUC {_fc(r['build_auc'], '.3f')}")
        lines += _ridge_lines(d)
        lines += [f"注: {n}" for n in d["notes"]]
        return {**d, "role": "position"}, "\n".join(lines), 0
    d = s.direction_key(contrast, role=role, name=name, layers=Ls, subset=subset, max_tokens=max_tokens, pseudo=pseudo,
                        iv=_iv_arg(iv), seed=c.seed, progress=s.progress, prior_max_tokens=prior_max_tokens)
    lines = [f"{d['path']}(键 {d['name']}、{d['role']}、MLP 输入空间、{d['seconds']:.1f} 秒)"]
    for r in d["layers"]:
        if d["role"] == "one":
            lines.append(f"  L{r['layer']}: 反应平均值 {r['response_mean']:.3f} ± {r['response_sd']:.3f}(最小 {r['response_min']:.2f}、最大 {r['response_max']:.2f}、{r['rows']} 个位置)")
        else:
            lines.append(f"  L{r['layer']}: kn {r['kn']:.3f}、目标问题 {r['examples_a']}、其他问题 {r['examples_b']}、创建所用问题上的差 {r['build_selectivity']:+.3f}"
                         f"(比较用键的 p95 {_f(r['pseudo_selectivity_p95'], '+.3f')})")
    lines += [f"注: {n}" for n in d["notes"]]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "verify", "nw verify")
def nw_verify(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
              direction: Optional[str] = typer.Option(None, "--direction", help="省略 @NAME 时单元的默认方向"),
              key: Optional[str] = typer.Option(None, "--key", help="省略 #KEY 时单元的默认键"),
              text: Optional[list[str]] = typer.Option(None, "--text", help="要读取的文本(默认是英文和日文各一句)。可指定多个"),
              iv: Optional[list[str]] = typer.Option(None, "--iv", help="在预先应用此干预(配方名称或路径，或单元的写法)的状态下验证"),
              contrast: Optional[Path] = typer.Option(None, "--contrast", help="对照集。传入后，用目标场景问题的无干预回复来验证（在键打开的位置检查量化舍入造成的偏差）"),
              subset: str = typer.Option("all", "--subset", help="--contrast 的问题：all（默认）/ odd / even"),
              n_prompts: int = typer.Option(6, "--prompts", help="从 --contrast 使用的问题数"),
              max_tokens: int = typer.Option(48, "--max-tokens", help="--contrast 的回复长度")):
    """验证 nw 的 LoRA 是否按公式工作。逐层检查被覆盖神经元的门控、输入、激活是否符合公式，其他神经元是否没有变化，
    MLP 输出的变化是否为 (新激活 × 新列) − (原激活 × 原列)。
    --contrast を渡すと、鍵が開く文(狙う場面の質問と返事)で確かめる。書き換えたニューロンの活性が同じブロックのほかの活性より
    ずっと大きいと、量子化の丸めで出力が式からずれる(ユニットに !kauto を付けると、活性を小さくして避けられる)。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, default_direction=direction, default_key=key)
    d = s.nw_verify(r, texts=text or None, iv=_iv_arg(iv), contrast=None if contrast is None else str(contrast), subset=subset,
                    n_prompts=n_prompts, max_tokens=max_tokens)
    lines = []
    for x in d["layers"]:
        ns = ",".join(map(str, x["neurons"][:8])) + (f"，…（共 {len(x['neurons'])} 个）" if len(x["neurons"]) > 8 else "")
        lines.append(f"L{x['layer']} N{ns}: 门控误差 {x['gate_err']:.2e}、输入误差 {x['up_err']:.2e}、激活误差 {x['act_err']:.1e}、"
                     f"其他神经元的变化 {x['others_changed_max']:.1e}、输出变化的相对误差(中位数){x['out_rel_err_median']:.2e}、"
                     f"激活值最大值 {x['act_max']:.3g}（各块最大值的中位数 {x['block_max_median']:.3g}）、倍率 k "
                     + "、".join(f"{v:.3g}" for v in x["kscale"].values()) + f"  {'○' if x['ok'] else '×'}")
    lines.append(f"{'合格' if d['ok'] else '不合格'}(门控、输入、输出误差 < 5%，激活误差 < 0.1%，其他神经元的变化 < 1e-4。"
                 "门控和输入仍会残留 1～2% 的偏差，来自按量化状态相乘与把行还原为 float 后相减的计算差异)")
    return d, "\n".join(lines), 0 if d["ok"] else 1


@gne_command(nw_app, "check", "nw check")
def nw_check(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
             contrast: Path = typer.Option(..., "--contrast", help="对照集(user_prompts = 目标场景、dont_touch = 不希望写入的场景)"),
             direction: Optional[str] = typer.Option(None, "--direction", help="省略 @NAME 时单元的默认方向"),
             key: Optional[str] = typer.Option(None, "--key", help="省略 #KEY 时单元的默认键"),
             subset: str = typer.Option("odd", "--subset", help="使用的问题: odd(默认。创建键时未使用的一侧)/ even / all"),
             replies: str = typer.Option("own", "--replies", help="own(读取应用配方后创建的回复，并保持配方应用状态 = 实际发生的情况)/ base(读取无干预的回复，但应用配方)"),
             max_tokens: int = typer.Option(96, "--max-tokens"),
             n_pos: int = typer.Option(8, "--positions", help="从位置 0 起逐位置输出到第几个(之后合并显示)"),
             low: float = typer.Option(0.4, "--low", help="逐题数值：某区间写入量（目标量 = 1）低于此值的问题计为“几乎未写入”"),
             leak: float = typer.Option(0.2, "--leak", help="逐题数值：在不希望写入的场景中，若某分段位置全部单元的写入量合计绝对值达到此值，就把该问题计为“误写入”（按组的泄漏表也使用同一阈值）"),
             over: float = typer.Option(1.2, "--over", help="逐题数值：某区间各位置全部单元写入量合计超过此值的问题计为“超过目标量”"),
             top: int = typer.Option(5, "--top", help="按写入量从小到大显示多少个未充分写入的问题"),
             name: Optional[str] = typer.Option(None, "--name", help="结果文件名（<root>/behave/<model_id>/<名称>_check.json，包含逐题记录）。省略时使用配方名"),
             iv: Optional[list[str]] = typer.Option(None, "--iv", help="在预先应用此干预(配方名称或路径，或单元的写法)的状态下测量"),
             pos_bins: Optional[str] = typer.Option(None, "--pos-bins", help="按此分段输出逐位置表（例如 0,1-3,4-15,16-63,64-）。要读取长回复后半部分的位置时，将 --max-tokens 设为足以写完回复的长度（例如 2048）"),
             match: Optional[str] = typer.Option(None, "--match", help="before:<正则表达式> 或 after:<正则表达式>（例如 'after:[。！？\\n]' = 句子结束后的位置）。按匹配位置（match）和其他位置（other）分开输出"),
             prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """按位置类型输出键的反应和实际写入量(以 α·d 为 1)。在目标场景(对照集的问题)和不希望写入的场景
    (dont_touch 组)中，从回复位置 0(开始书写之前)起依次显示。检查是否存在写入量远大于 1 的位置、
    在不希望写入的场景中偏离 0 的位置，以及为负(反向)的位置。
    平均值表之后会输出逐题数值摘要：按区间（单元负责的回复位置范围）显示几乎未写入的问题数、超过目标量的问题数，
    以及未充分写入问题的排名（问题与回复开头）。平均值会掩盖部分问题完全未写入的情况。
    逐题记录会进入 --json 和结果文件。
    最后，输出不希望写入的场景按组的泄漏表：按组、按分段显示写入目标量 --leak（默认 0.2）以上的问题数和平均写入量。
    还会显示仅位置 0（开始写回复之前）的数量。第一行显示单元的键由哪种方式（mean / ridge）构建。
    対照集合に会話の形(1 ターン / 複数ターン / system あり)が混ざっていれば、形ごとの数(狙う場面で ρ ≥ b の割合、書き込みたくない
    場面で書いてしまった質問の数)も出す。前のやり取りの応答(content: null)は、読む前に無介入のモデルで埋める。"""
    import re as _re
    from .nwrite import key_fit_line, question_lines
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, default_direction=direction, default_key=key)
    save = name or (r.name if r.name and _re.fullmatch(r"[\w.\-]+", r.name) else "recipe")
    d = s.nw_check(r, contrast, subset=subset, max_tokens=max_tokens, replies=replies, n_pos=n_pos, iv=_iv_arg(iv), low=low, over=over,
                   leak=leak, top=top, save=save, pos_bins=pos_bins, positions=match, prior_max_tokens=prior_max_tokens)
    lines = [f"对照集 {d['contrast']}(subset {d['subset']}、回复 {d['replies']}、{d['seconds']:.0f} 秒)。值为写入量的平均值(α·d 为 1。括号内为最小～最大)",
             key_fit_line(d.get("key_fit"))]
    for g, x in d["groups"].items():
        lines.append(f"[{g}] {x['n']} 个问题、循环 {x['loops']}")
        for u in x["units"]:
            cells = []
            for b, p in u["positions"].items():
                a = p["amount"]
                cells.append(f"{b}: " + ("—" if a is None else f"{a['mean']:+.2f}({a['min']:+.2f}～{a['max']:+.2f})"))
            lines.append(f"  {u['unit']}\n    " + "  ".join(cells))
    lines += question_lines(d)
    lines += form_lines(d)
    lines += [f"注: {n}" for n in d["notes"]] + [f"结果（逐题记录）：{d['path']}"]
    return d, "\n".join(lines), 0


def form_lines(d: dict) -> list[str]:
    """nw check の会話の形ごとの数(形が 2 つ以上あるときだけ)。"""
    out = []
    for g, x in d["groups"].items():
        bf = x.get("by_form") or {}
        if len(bf) < 2:
            continue
        out.append(f"[{g}] 按会话形式（已写完的回复 {x.get('finished')}/{x['n']}）")
        for f, y in bf.items():
            cells = []
            for sg, v in y["segments"].items():
                cells.append(f"{sg}: ρ≥b {v['rho_ge_b']:.0%}" if "rho_ge_b" in v else f"{sg}: 写入 {v['leak']}/{v['n']}")
            out.append(f"  {f} {y['n']} 题  " + "  ".join(cells))
    return out


@gne_command(nw_app, "prior", "nw prior")
def nw_prior(c: Common, holder: dict,
             contrast: Path = typer.Option(..., "--contrast", help="对照集（每道问题带 {\"role\": \"assistant\", \"content\": null} 前文回复）"),
             out: Optional[Path] = typer.Option(None, "--out", help="输出目标（YAML）。省略则为 <root>/contrasts/prior/<名称>-<哈希>.yaml"),
             max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help=_PRIOR_MT)):
    """対照集合の、前のやり取りのアシスタントの応答(content: null)を、無介入のモデルに書かせて埋めた対照集合を書く。
    埋めるときに使うのは、その問の system(あれば)とその応答より前のメッセージだけ(群の system・レシピは使わない)。greedy、
    思考なし。埋めた応答は <root>/prior/<model_id>/replies.json に覚えておき、同じ会話・同じ上限なら作り直さない。
    キーの作成(gne nw key・gne direction key・gne nw pipeline)と gne nw check は、これを読む前に自動で行う。ほかの道具に渡すときや、
    埋めた応答を読んで確かめるときに使う。会話の形(single / multi_turn / system / system_multi_turn)ごとの数も出す。"""
    from .prior import fill_file
    s = holder["session"] = c.session()
    d = fill_file(s, contrast, max_tokens=max_tokens, out=out, progress=s.progress)
    lines = [f"{d['path']}(已填充回复 {d['filled']}: 新生成 {d['generated']}、缓存 {d['cached']}、因上限 {d['max_tokens']} 截断 {d['cut']})"]
    for g, f in d["forms"].items():
        lines.append(f"  {g}: " + "、".join(f"{k} {v}" for k, v in f.items()))
    return d, "\n".join(lines), 0


@gne_command(nw_app, "try", "nw try")
def nw_try(c: Common, holder: dict,
           direction: str = typer.Option(..., "--direction", help="带分段的方向名称（用 gne direction --positions response --segments 0,1-3,4- 创建）"),
           contrast: Path = typer.Option(..., "--contrast", help="对照集（user_prompts = 目标场景的问题，dont_touch = 不希望写入的场景的问题）"),
           layers: Optional[str] = typer.Option(None, "--layers", help="要添加到的层（例 11-23 或 11,18,23）。省略时使用创建方向时叠加的层（--stack-layers）"),
           alpha: str = typer.Option("0.9", "--alpha", help="强度。只写一个值时用于所有分段；按分段设置则写 1,1,0.8（按分段顺序）"),
           prompts: Optional[Path] = typer.Option(None, "--prompts", help="目标场景的问题文件（JSON / YAML 列表）。省略时使用对照集的前 -n 个问题"),
           n: int = typer.Option(12, "-n", "--n", help="问题数（目标场景、不希望写入的场景各 n 个）"),
           max_tokens: int = typer.Option(120, "--max-tokens", help="生成回复的长度"),
           match: Optional[str] = typer.Option(None, "--match", help="用于统计匹配回复的正则表达式（省略时使用对照集的 validate.match）"),
           temperature: float = typer.Option(0.0, "--temperature", help="大于 0 时采样（种子为 --seed，并按问题偏移）。默认 greedy"),
           others: bool = typer.Option(True, "--others/--no-others", help="也让其回答不希望写入的场景的问题（不添加任何向量）"),
           baseline: bool = typer.Option(True, "--baseline/--no-baseline", help="同时生成目标场景问题在未添加方向时的回复"),
           name: Optional[str] = typer.Option(None, "--name", help="结果文件名（<root>/behave/<model_id>/<名称>_try.json）。省略时使用「方向名_由设置生成的 6 个字符」；层、强度、问题、长度、温度、种子等不同就会写到不同文件。指定后会使用该名称，并覆盖同名旧结果（会显示注记）。想比较的结果请用 --name 区分"),
           iv: Optional[list[str]] = typer.Option(None, "--iv", help="先应用此干预（配方名称或路径，或单元写法）再试运行")):
    """在写入权重前试运行。将带分段的方向直接加到层输出，而不经过神经元或键，以此生成回复（在回复位置的分段边界处切换
    control vector）。只对目标场景问题的回复添加方向（场景由问题组决定，替代写入权重时的场景键）。改变层和分段强度，比较回复以及
    可机械统计的项目（重复、空回复、正则匹配）后，再进入 gne nw neurons 及后续步骤。可添加的层为 1 到最终层的前一层。"""
    from .behave import load_prompts
    s = holder["session"] = c.session()
    d = s.nw_try(direction, contrast, layers=layers, alpha=alpha, prompts=load_prompts(prompts) if prompts else None, n=n,
                 max_tokens=max_tokens, match=match, temperature=temperature, seed=c.seed, others=others, baseline=baseline,
                 name=name, iv=_iv_arg(iv))
    lines = [f"方向 {d['direction']}、层 {','.join(map(str, d['layers']))}、分段 {','.join(d['segments'])}，强度 {','.join(f'{a:g}' for a in d['alphas'])}"
             f"（{'greedy' if not d['temperature'] else '温度 ' + format(d['temperature'], 'g') + ' · 种子 ' + str(d['seed'])}，{d['seconds']:.0f} 秒）"]
    lab = {"scene": "目标场景（已添加）", "baseline": "目标场景（未添加）", "others": "不希望写入的场景（未添加）"}
    for k in ("scene", "baseline", "others"):
        if k not in d:
            continue
        x = d[k]["counts"]
        lines.append(f"[{lab[k]}] {x['n']} 个问题：陷入重复的回复 {x['loop']}、空 {x['empty']}、达到长度上限被截断 {x['at_limit']}、平均 {x['tokens']} 个 token"
                     + (f"、正则匹配 {x['match']}" if "match" in x else ""))
    for k in ("scene", "others"):
        if k not in d:
            continue
        lines.append(f"--- {lab[k]} ---")
        for r in d[k]["replies"]:
            lines.append(f"Q: {r['prompt']}\nA: {r['text']}" + ("  [重复]" if r["loop"] else ""))
    lines += [f"注: {x}" for x in d["notes"]] + [f"结果: {d['path']}"]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "pipeline", "nw pipeline")
def nw_pipeline(c: Common, holder: dict,
                contrast: Path = typer.Option(..., "--contrast", help="对照集（user_prompts = 目标场景的问题，dont_touch = 不希望写入的场景的问题）"),
                layers: str = typer.Option(..., "--layers", help="写入层（例如 11-23 或 11,18,23。因模型而异。由使用者决定）"),
                alpha: Optional[str] = typer.Option(None, "--alpha", help="强度（默认 0.9）。只写一个值时用于所有分段；按分段设置则写 1,1,0.8（按分段顺序）"),
                cap: Optional[str] = typer.Option(None, "--cap", help="带上限形式的阈值 a-b（默认 0.4-0.8）。写一个值时应用于所有分段；按分段设置则写 0.4-0.8,0.3-0.7,0.3-0.7（按分段顺序）。键响应低于 a 时几乎不写入，高于 b 时封顶在目标量"),
                direction: Optional[str] = typer.Option(None, "--direction", help="已有方向的名称。传入后直接使用该方向而不重建（分段、层或叠加层不匹配时报错）。省略则新建"),
                segments: Optional[str] = typer.Option(None, "--segments", help="回复位置的分段（默认 0,1-3,4-），或 before:<正则表达式>"),
                form: Optional[str] = typer.Option(None, "--form", help="形式：cap（带上限的配对，默认）/ two（两个键）/ one（一个键）"),
                name: Optional[str] = typer.Option(None, "--name", help="方向与键的名称（默认为对照集的 name）"),
                save: Optional[str] = typer.Option(None, "--save", help="将生成的单元写入配方文件（以 .yaml 结尾的路径，或名称 = <root>/recipes/<名称>.yaml）。可直接传给 gne nw verify --recipe。省略则不写"),
                same_reply: Optional[bool] = typer.Option(None, "--same-reply/--no-same-reply", help="用两侧读取同一回复的差异来创建方向（默认创建）"),
                stack: Optional[bool] = typer.Option(None, "--stack/--no-stack", help="让上层方向使用写入下层后的剩余部分（默认使用。耗时随层数增加）"),
                stack_fast: Optional[bool] = typer.Option(None, "--stack-fast/--no-stack-fast", help="在创建方向的阶段，把逐层重读改为快速读取（对连续分段的范围一次读取。默认关闭）。大型模型上创建方向会快得多，但方向会略有变化（与默认读取创建的方向 cos 不低于 0.999）。适合比较层与强度的探索；制作要分发的成品时不要开启。与 --direction 一起传入时不会生效（会给出提示）"),
                rekey: Optional[bool] = typer.Option(None, "--rekey/--no-rekey", help="在应用生成的单元的状态下重建键（默认重建）"),
                key_fit: Optional[str] = typer.Option(None, "--key-fit", help="位置键的构建方式：mean（默认。现有做法）/ ridge（最小二乘键。将每个位置分别作为一行，用闭式解求出在目标写入位置返回 1、在不希望写入位置返回 0 的键。不希望写入位置的权重按“场景组（dont_touch 的组的 name 与目标场景的其他区间）× 位置分段（--segments）”的每个单元格相同）。应用配方后重建键的阶段也使用相同构建方式。键计算在 CPU 上进行，层和问题较多时需要数分钟（会计入估算）。已在 1 个模型、1 个性格上验证（docs/fish.md §3）"),
                key_c: Optional[float] = typer.Option(None, "--key-c", help=_KEY_C),
                key_conv_cells: Optional[bool] = typer.Option(None, "--key-conv-cells", help=_KEY_CONV),
                kscale: Optional[str] = typer.Option(None, "--kscale", help="auto 时给单元添加 !kauto（避免量化舍入的倍率。docs/fish.md §6）。默认不添加"),
                remove: Optional[str] = typer.Option(None, "--remove", help="rm / rmbase 将单元设为移除成分形式（!rm / !rmbase。仅限带上限的形式）。默认为相加形式"),
                prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT),
                token: Optional[list[str]] = typer.Option(None, "--token", help="方向不由对照集差值构建，而由输出层矩阵中该 token 的行构建（例如 '<|im_end|>' = 用结束 token 不回复，'◇' = 标记。与 --token-delta 一起使用。docs/fish.md §5）"),
                token_delta: Optional[float] = typer.Option(None, "--token-delta", help="--token 的目标 logit 上升量 Δ（用 gne direction token-scan 选择）"),
                pseudo: Optional[int] = typer.Option(None, "--pseudo", help="比较用键的数量（默认 4）"),
                max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="用键与写入量生成回复的长度（默认 96）"),
                response_tokens: Optional[int] = typer.Option(None, "--response-tokens", help="用方向生成回复的长度（默认 96）"),
                top: int = typer.Option(20, "--top", help="神经元表中每层显示的数量"),
                iv: Optional[list[str]] = typer.Option(None, "--iv", help="先应用此干预（配方名称或路径，或单元写法）再创建"),
                full: bool = typer.Option(False, "--full", help="使用 --json 时输出完整结果而非摘要（神经元表、键表、写入量明细。可能有数十万字）"),
                yes: bool = _YES):
    """一次性构建 FiSH（与 UI 的“全部构建”、作业 fish_pipeline 相同）：方向 → 神经元表 → 键 → 单元 → 在应用该单元的状态下重建键
    → 是否符合公式 → 写入量。层和强度使用传入的值（不会自动决定）。神经元按活跃度从低到高的表自上而下使用
    （若要重新选择，请查看 gne nw neurons 的表并编写配方）。输出为简短摘要（是否符合公式、单元和神经元数量、写入量、
    逐题数值数量、配方保存位置）。加上 --save 后会写出配方，可直接传给 gne nw verify / check / export 的 --recipe。
    使用 --direction NAME 可直接使用已有方向而不重建。使用 --cap 可按分段设置带上限形式的阈值。
    --stack-fast 只把创建方向的阶段改为快速读取（适合探索。方向会略有变化。摘要会显示使用了哪种读取方式创建的方向）。
    --key-fit ridge 会把位置键改为最小二乘键（按单元格加权；默认为现有做法）。不希望写入的场景（dont_touch）中，
    除了问题，还应把非问题发言（近况汇报、邀请、问候、请求、自言自语）按类型分组加入。摘要会显示键的构建方式，
    以及不希望写入场景按组的泄漏表。"""
    from . import fish
    from .jobs import _fish_pipeline
    if not parse_layers(layers):
        raise GneError("BAD_ARGS", "--layers 中请指定要写入的层", "例如 --layers 11-23")
    s = holder["session"] = c.session()
    p = {"contrast": str(contrast), "layers": layers, "alpha": alpha, "cap": cap, "direction": direction, "segments": segments,
         "form": form, "name": name, "save": save,
         "same_reply": same_reply, "stack": stack, "stack_fast": stack_fast, "rekey": rekey, "pseudo": pseudo,
         "max_tokens": max_tokens, "response_tokens": response_tokens, "top": top, "iv": _iv_arg(iv), "key_fit": key_fit, "key_c": key_c,
         "key_conv_cells": key_conv_cells, "kscale": kscale, "remove": remove, "prior_max_tokens": prior_max_tokens,
         "token": token or None, "token_delta": token_delta}
    p = {k: v for k, v in p.items() if v is not None}
    if save is not None:
        fish.recipe_file(s, save)                    # 保存先が読めなければ、見積もりの前に止める
    if cap is not None:                              # しきい値が読めなければ、見積もりの前に止める
        fish.caps_of(cap, len(fish._segments(segments)), form or fish.DEFAULTS["form"])
    from .keyed_ridge import check_c, check_key_fit
    kf = check_key_fit(key_fit)                      # 鍵の作り方・強さが読めなければ、見積もりの前に止める
    if check_c(key_c) is not None and kf != "ridge":
        raise GneError("BAD_ARGS", "--key-c（正则化强度）只能与 --key-fit ridge 一起使用")
    if kf == "ridge" and fish.before_mode(fish._segments(segments)):
        raise GneError("BAD_ARGS", "最小二乘键（--key-fit ridge）只能用于回复位置分段（0,1-3,4- 等）的键",
                       "写入位置为 before:<正则表达式> 时，请使用现有做法（--key-fit mean）创建")
    _gate(s, "fish_pipeline", p, yes, None)
    d = _fish_pipeline(s, **p)
    out = d if full else {**d["summary"], "units": d["units"], "contrast_path": d["contrast_path"]}
    return out, fish.summary_text(d), 0 if d["summary"]["ok"] else 1


@gne_command(nw_app, "export", "nw export")
def nw_export(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
              out: Optional[Path] = typer.Option(None, "--out", "-o", help="输出(默认 <root>/export/<配方名>-nw.lora.gguf)"),
              direction: Optional[str] = typer.Option(None, "--direction", help="省略 @NAME 时单元的默认方向"),
              key: Optional[str] = typer.Option(None, "--key", help="省略 #KEY 时单元的默认键"),
              bake: bool = typer.Option(False, "--bake", help="烧录(不支持。会返回明确错误)"),
              strip_meta: bool = typer.Option(False, "--strip-meta", help="供他人使用的版本：不写入 gne 的记录（gne.nw）和可识别原始模型的值（原始模型标识符、名称字段中的原始模型名和配方名）。名称字段由 --name 指定（省略时为 adapter）"),
              name: Optional[str] = typer.Option(None, "--name", help="文件的名称字段（general.name）。省略时为「<原始模型名> nw <配方名>」，使用 --strip-meta 时为 adapter")):
    """把 nw 单元导出为 LoRA 适配器 GGUF(用 llama.cpp 的 --lora 应用)。通过替换 ffn_gate、ffn_up、ffn_down，
    每个神经元对应 3 个秩 1 张量。不提供烧录(Q8_0 的 ffn_down 中 32 个权重共享一个倍率，
    只把 1 列替换成方向时误差会超过九成)。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe, default_direction=direction, default_key=key)
    if bake:
        s._no_nw(r, bake=True)
        raise GneError("BAD_ARGS", "计算生成的神经元(nw)不能烧录", "请导出为 LoRA 适配器(不加 --bake)")
    out = out or (s.store.root / "export" / f"{r.name or 'recipe'}-nw.lora.gguf")
    d = s.nw_export(r, out, strip_meta=strip_meta, name=name)
    d.pop("warnings", None)
    lines = [f"{d['path']}({d['bytes'] / 1e6:.2f} MB、LoRA、名称字段 {d['general_name']!r}"
             + ("，不包含 gne 记录、原始模型名或标识符" if d.get("strip_meta") else "") + ")"]
    for x in d["nw"]:
        if x["form"] == "map":                         # FiSH+ の写像: ニューロンは数だけ出す
            lines.append(f"  L{x['layer']} 映射 {x['direction']}：秩 {x['rank']}（神经元 {len(x['neurons'])} 个）、s {x['s']:g}、"
                         f"阈值 {x['a']:g}-{x['b']:g}、α {x['alpha']:+g}")
            continue
        lines.append(f"  L{x['layer']} N{','.join(map(str, x['neurons']))}: {x['form']}、s {x['s']:g}、α {x['alpha']:+g}、方向 {x['direction']}、键 {x['key']}"
                     + (f" & {x['key2']}" if x["key2"] else "") + f"、在键有反应的位置 |α|‖d‖ = {x['norm']:.2f}")
    lines.append("在 llama.cpp 中用 --lora <此文件> 应用(倍率 1)。")
    return d, "\n".join(lines), 0


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _num(v, fmt=".3f") -> str:
    return "—" if v is None else format(v, fmt)


@gne_command(nw_app, "map", "nw map")
def nw_map(c: Common, holder: dict,
           contrast: Path = typer.Option(..., "--contrast", help="对照集（system_a = 生成示范回复的指令、user_prompts = 问题、dont_touch = 不希望写入的场景的问题组）"),
           layers: str = typer.Option(..., "--layers", help="构建映射的层（例如 12 或 8,12,16。逐层求解并列出预估表）"),
           name: Optional[str] = typer.Option(None, "--name", help="映射名称（默认 <对照集 name>_map）"),
           rank: int = typer.Option(256, "--rank", help="保存的秩上限（每个分量 2 个神经元。使用的秩可用单元的 !rR 减少）"),
           subset: str = typer.Option("even", "--subset", help="用于构建的问题：even（默认。其余用于预估表和 map-check）/ odd / all"),
           max_tokens: int = typer.Option(64, "--max-tokens", help="示范回复和 dont_touch 回复的长度"),
           rise: float = typer.Option(0.2, "--rise", help="关键位置：在指令下，示范 token 的概率上升超过此值的位置"),
           top_p: float = typer.Option(0.3, "--top-p", help="关键位置：在指令下最可能的 token 发生变化，且其概率大于此值的位置"),
           keep_rest: float = typer.Option(0.3, "--keep-rest", help="非关键示范位置中，作为值为 0 的行保留下来的比例"),
           first_weight: float = typer.Option(3.0, "--first-weight", help="每条回复中，第一个关键位置的权重"),
           key_ridge: float = typer.Option(0.1, "--key-ridge", help="场景键和近似返回 1 的键的岭回归强度"),
           map_ridge: float = typer.Option(0.3, "--map-ridge", help="映射的岭回归强度"),
           cap: str = typer.Option("0.4-0.8", "--cap", help="门控阈值 a-b（场景键输出在 a 处几乎关闭，在 b 处几乎打开）"),
           s: float = typer.Option(16.0, "--s", help="门控倍率"),
           neurons: Optional[str] = typer.Option(None, "--neurons", help="要覆盖的神经元（JSON。层 → 编号列表，秩 × 2 个）。省略时，按与 gne nw neurons 相同的测法，从活跃度最小的开始取"),
           thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="回复带思考 / 不带思考生成（省略则使用模型默认值）"),
           prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """FiSH+ の写像を作る(docs/fish-plus.md)。指示(system_a)つきのモデル自身の返事を、指示あり・なしで読み、返事の位置ごとに
    「MLP の入力 → 層の出口の残差の差」を集めて、場面の鍵(リッジ回帰)と、書くベクトルを作る写像(リッジ回帰 → 特異値分解)を解く。
    学習(誤差逆伝播)は使わない。結果は層ごとの見込みの表。使う層・階数・強さは、gne nw map-check で当てて測って決める。"""
    import re as _re
    m = _re.fullmatch(r"([\d.]+)-([\d.]+)", cap.strip())
    if not m:
        raise GneError("BAD_ARGS", f"--cap 需要 a-b 的形式（例如 0.4-0.8。{cap!r}）")
    try:
        nj = None if neurons is None else {int(k): v for k, v in json.loads(neurons).items()}
    except (ValueError, AttributeError) as e:
        raise GneError("BAD_ARGS", f"无法把 --neurons 读作 JSON（{e}）", '示例 --neurons \'{"12": [5, 9, 20, 31]}\'') from e
    s_ = holder["session"] = c.session()
    d = s_.nw_map_build(contrast, layers=parse_layers(layers), name=name, rank=rank, subset=subset, max_tokens=max_tokens, rise=rise,
                        top_p=top_p, keep_rest=keep_rest, first_weight=first_weight, key_ridge=key_ridge, map_ridge=map_ridge,
                        cap=(float(m.group(1)), float(m.group(2))), s=s, neurons=nj, thinking=thinking, seed=c.seed or 0,
                        prior_max_tokens=prior_max_tokens, progress=s_.progress)
    lines = [f"映射 {d['name']} → {d['path']}",
             f"用于构建的问题 {d['questions_fit']}（留作验证的问题 {d['questions_held_out']}）、不希望写入的场景的回复 {d['background_fit']}"
             f"（验证用 {d['background_held_out']}）、关键位置 {d['decisive']} / 回复位置 {d['positions']}"
             + (f"、无法读取的问题 {len(d['skipped'])}" if d["skipped"] else ""),
             f"要覆盖的神经元：{'传入的编号' if d['neurons_from'] == 'given' else '按活跃度从小到大'}"]
    for row in d["layers"]:
        st = row.get("held_out") or row["fit"]
        which = "验证用问题" if row.get("held_out") else "用于构建的问题（偏乐观的值）"
        lines.append(f"L{row['layer']}（秩 {row['rank']}，{which}上的预估）：关键位置中门控打开的比例 {_pct(st['gate_open_decisive'])}、"
                     f"背景位置中门控打开的比例 {_pct(st['gate_open_background'])}、近似返回 1 的键 {_num(st['one_mean'])} ± {_num(st['one_sd'])}")
        for r in st["ranks"]:
            lines.append(f"    秩 {r['rank']:>4}（神经元 {r['units']:>4}）：方向一致度 {_num(r.get('cos'))}、写入大小 {_num(r.get('size'))}、"
                         f"向背景写入的大小 {_num(r.get('background_size'), '.4f')}")
        lines.append(f"    单元：{row['unit']}（若要减少秩，在后面加 !rR）")
    lines += ["预估仅根据读取到的行计算。请用 gne nw map-check --unit … --contrast … 应用并实测。"]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "map-check", "nw map-check")
def nw_map_check(c: Common, holder: dict, recipe: Optional[Path] = _RECIPE, unit: Optional[list[str]] = _UNIT,
                 contrast: Path = typer.Option(..., "--contrast", help="构建映射所用的对照集"),
                 subset: str = typer.Option("odd", "--subset", help="要测量的问题：odd（默认。构建用 even 时，使用未用过的一侧）/ even / all"),
                 max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="示范回复的长度（默认使用构建映射时的值）"),
                 replies: int = typer.Option(4, "--replies", help="读取并确认的回复数量（来自目标场景和 dont_touch）。0 表示不生成"),
                 reply_tokens: int = typer.Option(64, "--reply-tokens", help="读取并确认的回复长度"),
                 thinking: Optional[bool] = typer.Option(None, "--thinking/--no-thinking", help="回复带思考 / 不带思考生成（省略则使用模型默认值）"),
                 prior_max_tokens: Optional[int] = typer.Option(None, "--prior-max-tokens", help=_PRIOR_MT)):
    """FiSH+ の写像のユニットを当てて測る。作成に使っていない質問で、決め手の位置のいちばん確からしいトークンが教えるトークンになった
    割合、dont_touch の返事でいちばん確からしいトークンが変わった割合、層の出口の残差の変化と教える値の向きの一致・倍率を出し、
    当てた返事を数件並べる。"""
    s = holder["session"] = c.session()
    r = s.recipe(units=unit, path=recipe)
    d = s.nw_map_check(r, contrast, subset=subset, max_tokens=max_tokens, replies=replies, reply_tokens=reply_tokens, thinking=thinking,
                       prior_max_tokens=prior_max_tokens, progress=s.progress)
    lines = [f"单元：{'、'.join(d['units'])}（测量的问题 {d['questions']}，关键位置 {d['decisive']} / {d['positions']}）",
             f"关键位置上，最可能的 token 成为示范 token 的比例：{_pct(d['taught_top1'])}（应用前 {_pct(d['taught_top1_base'])}）",
             f"dont_touch 的回复中，最可能的 token 发生变化的位置比例：{_pct(d['background_flip'])}（{d['background_positions']} 个位置）"]
    for g, x in d["groups"].items():
        lines.append(f"    {g}：问题 {x['questions']}、变化位置 {_pct(x['flip_share'])}、残差变化大小 {_num(x['change_size'], '.4f')}")
    lines.append(f"层 {d['measured_layer']} 出口的残差变化与示范值：方向一致度 {_num(d['cos'])}、与示范值匹配的倍率 {_num(d['scale_to_match'])}")
    for x in d["replies"]:
        lines.append(f"[{x['group']}] {x['q'][:80]}")
        lines.append(f"    应用后的回复：{x['reply'][:200]!r}")
        lines.append(f"    应用前：      {x['base'][:200]!r}")
        if "taught" in x:
            lines.append(f"    示范回复：    {x['taught'][:200]!r}")
    lines += d["notes"]
    return d, "\n".join(lines), 0


@gne_command(nw_app, "maps", "nw maps")
def nw_maps(c: Common, holder: dict):
    """保存してある FiSH+ の写像の一覧。"""
    s = holder["session"] = c.session()
    rows = s.nw_maps()
    lines = [f"{x['name']}: " + ("无法读取（" + x["error"] + "）" if "error" in x else
                                 "、".join(f"L{y['layer']} 秩 {y['rank']}" for y in x["layers"]) + f"、对照集 {x['contrast']}") for x in rows]
    return {"maps": rows}, "\n".join(lines) or "没有映射（用 gne nw map 构建）", 0


@gne_command(heads_app, "geometry", "heads geometry")
def heads_geometry(c: Common, holder: dict,
                   name: str = typer.Option(..., "--name", help="heads writes 的保存名（<root>/heads/<model_id>/<名称>.writes.npz）"),
                   parts: str = typer.Option("layer", "--parts", help="行单位：layer（逐层）/ attn,mlp（注意力整体输出与 MLP 整体输出。注意力整体输出在线性注意力层中为线性注意力输出）/ layer,attn,mlp"),
                   normalize: str = typer.Option("both", "--normalize", help="奇异值分解前是否统一行（层）大小：rows / none / both（两种都输出）"),
                   top_k: Optional[int] = typer.Option(None, "--top-k", help="贡献率、逐层解释率、保存方向最多输出到第几个（默认 6）"),
                   layers: Optional[str] = typer.Option(None, "--layers", help="使用的层（例如 10-30，默认为材料的全部层）"),
                   min_half_cos: Optional[float] = typer.Option(None, "--min-half-cos", help="不可靠标记的基准（两个半边 cos 低于此值的行。默认 0.5）"),
                   compare: Optional[str] = typer.Option(None, "--compare", help="用于比较的方向向量（逗号分隔。默认使用 heads refine 的方向 <名称>_r1 等，若存在）"),
                   exclude_dims: Optional[str] = typer.Option(None, "--exclude-dims", help="从计算中排除的残差维度（例如 1234,567。根据每行的高位维度决定）"),
                   out_name: Optional[str] = typer.Option(None, "--out-name", help="结果的保存名（默认与 --name 相同）"),
                   permutations: Optional[int] = typer.Option(None, "--permutations", help="交换 A 与 B 标签生成基准的次数（仅在存在逐问题更新 <名称>.writes_q.npz 时。默认 200，0 表示关闭）"),
                   perm_seed: int = typer.Option(0, "--perm-seed", help="标签置换的随机种子"),
                   export_direction: Optional[str] = typer.Option(None, "--export-direction", help="将结果方向保存为此名称的方向向量（与 --export-from 一起使用）"),
                   export_from: Optional[str] = typer.Option(None, "--export-from", help="保存的方向：svd-rows:K / svd-none:K（奇异值分解第 K 个，所有层使用同一方向）/ within:K（各层按问题分解的残余第 K 个）/ update、update-attn、update-mlp（该层新加部分的方向 = 逐层更新差的方向。整层、注意力整体输出、MLP 整体输出）"),
                   force_export: bool = typer.Option(False, "--force-export", help="即使存在同名方向向量也替换")):
    """heads writes の材料の、層ごとの更新ベクトル(A 側の平均の更新 − B 側の平均の更新。その層が残差に足した量)を比べる。
    層どうしのコサイン類似度の行列、特異値分解(行の大きさをそろえる・そろえない。基準は、行が直交していたときの値と、半分どうしの
    差から作る雑音の目安)、質問を半分ずつに分けた差どうしの一致、方向ベクトルとの cos、同じ重みを 2 回使うモデルでは 1 回目と 2 回目、
    heads refine の方向との cos。heads writes --save-q で質問ごとの更新を保存してあれば、ラベル入れ替えの基準と、同じ層の中で
    質問ごとの差を分解した結果(1 本の方向で説明できる割合・取り残しの向きとその安定度)も出す。モデルは流さない(GPU を使わない)。
    かたまりや上位の向きは、更新の差が似ていることしか示さない(A と B の質問の話題・長さの違いも映る)。"""
    from .geometry import HALF_COS_MIN, PERMUTATIONS, TOP_K, human_lines
    s = holder["session"] = c.session()
    d = s.heads_geometry(name, parts=parts, normalize=normalize, top_k=TOP_K if top_k is None else top_k, layers=layers,
                         min_half_cos=HALF_COS_MIN if min_half_cos is None else min_half_cos, compare=compare,
                         exclude_dims=exclude_dims, out_name=out_name,
                         permutations=PERMUTATIONS if permutations is None else permutations, seed=perm_seed)
    lines = human_lines(d)
    if export_direction or export_from:
        if not (export_direction and export_from):
            raise GneError("BAD_ARGS", "--export-direction（名称）与 --export-from（如 svd-rows:K）必须一起传递")
        e = s.heads_geometry_export(d["name"], export_direction, export_from, force=force_export)
        d["export"] = e
        lines.append(f"已保存方向向量 {e['name']}：{e['path']}（{e['source']}、层 {e['layers']}、"
                     f"与选择层残差平均差的 cos {_f(e.get('cos_select'), '+.3f')}）")
        lines += ["  " + n["text"] for n in e["notes"]]
        lines.append(f"  用法：gne direction score --name {e['name']} / gne heads writes --name {e['name']} / "
                     f"gne headproj ablate --direction {e['name']} --per-layer")
    return d, "\n".join(lines), 0


# --- Inkling 2: 中を読むだけの道具(gne/inkling_read.py、docs/inkling2.md) -------------------------------------------------------

_INK_SPEC = typer.Option(..., "--spec", exists=True, help="对照集（公开模板：prompts_a / prompts_b，或 user_prompts 与 system_a）")
_INK_MAX = typer.Option(None, "--max-prompts", help="每侧问题数量的上限")
_INK_NAME = typer.Option(None, "--name", help="结果写入 <root>/inkling/<model_id>/<名称>.<类型>.json（省略则使用模板名称）")


def _ink_reader(c: Common, holder: dict):
    from .inkling_read import Reader
    s = holder["session"] = c.session()
    return s, Reader(s, progress=c.progress)


def _ink_save(s, name: str, kind: str, d: dict, arrays: dict | None = None) -> str:
    import re as _re

    import numpy as np
    if not _re.fullmatch(r"[\w.\-]+", name):
        raise GneError("BAD_ARGS", f"名称 {name!r} 只能包含英数字、_、-、.")
    out = s.store.root / "inkling" / s.meta.model_id
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.{kind}.json"
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    if arrays:
        np.savez(out / f"{name}.{kind}.npz", **arrays)
    return str(p)


def _ink_convs(spec: Path, max_prompts: Optional[int]):
    from .inkling_read import load_contrast
    A, B, nm = load_contrast(spec)
    if max_prompts:
        A, B = A[:max_prompts], B[:max_prompts]
    return A, B, nm


def _ink_step(st: dict) -> str:
    p = f"，第 {st['pass']} 次" if st["pass"] else ""
    return f"段 {st['step']:>2}（层 {st['layer']}{p}，流 {st['stream']}）"


@gne_command(inkling_app, "read", "inkling read")
def inkling_read_cmd(c: Common, holder: dict,
                     text: str = typer.Option(..., "--text", "-t", help="用户话语（放入聊天模板后运行）"),
                     names: str = typer.Option("l_out,ffn_mix,attn_out,ffn_out", "--names",
                                               help="要捕获的名称（逗号分隔。可通过 gne probe --list-names 查看。段按执行顺序）"),
                     steps: Optional[str] = typer.Option(None, "--steps", help="段（例 18-29。省略则为全部）"),
                     out: Path = typer.Option(..., "--out", help="输出的 .npz（名称-段 →（token、值））")):
    """段ごとの値を捕まえて .npz に書く(読むだけ。値の意味は docs/inkling2.md の「中を読む」)。"""
    import numpy as np

    from .inkling_read import want
    s, r = _ink_reader(c, holder)
    bases = [x.strip() for x in names.split(",") if x.strip()]
    ids = r.ids(text)
    r.fit([ids])
    cap = r.run(ids, want(bases, parse_layers(steps)))
    if not cap:
        raise GneError("NOT_FOUND", f"{', '.join(bases)} 不在图中", "请用 gne probe --list-names 确认名称")
    np.savez(out, **cap)
    lines = [f"{out}（{len(ids)} 个 token、{len(cap)} 个）"] + [f"  {k}: {tuple(v.shape)}" for k, v in sorted(cap.items())[:40]]
    return {"path": str(out), "n_tokens": len(ids), "names": {k: list(v.shape) for k, v in cap.items()}}, "\n".join(lines), 0


@gne_command(inkling_app, "check", "inkling check")
def inkling_check_cmd(c: Common, holder: dict,
                      spec: Path = typer.Option(Path(__file__).resolve().parent.parent / "configs" / "pipeline" / "question_kinds.json",
                                                "--spec", exists=True, help="用于取问题的对照集（使用 A 侧第一个问题）"),
                      steps: Optional[str] = typer.Option(None, "--steps", help="段（省略则为全部）")):
    """捕まえた値を、別の計算(流れの和・混ぜ方・繰り返しのゲート・W_o・短い畳み込み・専門家の和・SiTU)と突き合わせる。"""
    import numpy as np

    from .inkling_read import check
    s, r = _ink_reader(c, holder)
    A, _, _ = _ink_convs(spec, 1)
    d = check(r, A[0], steps=parse_layers(steps))
    lines = [f"核对（{d['n_tokens']} 个 token、{len(d['steps'])} 段）。值为相对误差 ‖捕获 − 计算‖ / ‖捕获‖ 的中位数 / 最大值"]
    lines += [f"  {k}: {v['median']:.2e} / {v['max']:.2e}（{v['n']} 项）" for k, v in d["errors"].items()]
    return d, "\n".join(lines), 0


@gne_command(inkling_app, "mix", "inkling mix")
def inkling_mix_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                    positions: str = typer.Option("all", "--positions", help="平均的 token：all / last"),
                    name: Optional[str] = _INK_NAME):
    """各段の深さ方向の注意の重み: attention と MLP の入力が、それまでのどの流れをどれだけ読むか、繰り返しのメッセージが前の回の
    どの流れを読むか、最後の出力の混ぜ方(対照集合の両側の質問で平均)。"""
    import numpy as np

    from .inkling_read import mix_summary
    if positions not in ("all", "last"):
        raise GneError("BAD_ARGS", "--positions 必须为 all 或 last")
    s, r = _ink_reader(c, holder)
    A, B, nm = _ink_convs(spec, max_prompts)
    d = mix_summary(r, A + B, positions=positions)
    d["path"] = _ink_save(s, name or nm, "mix", d)
    fmt = lambda labels, ws: " · ".join(f"{lab} {w:.2f}" for lab, w in zip(labels, ws, strict=True))  # noqa: E731
    lines = [f"深度方向注意力权重（{d['n_convs']} 个对话，{'全部 token' if positions == 'all' else '最后 token'}的平均）。"
             "顺序为保存的流从新到旧，最后是当前状态"]
    for st in d["steps"]:
        parts = []
        if "attn" in st:
            a = st["attn"]
            parts.append("attn " + (fmt(a["labels"], a["weights"][0]) if not a["queries"] else
                                    " / ".join(f"{q}: {fmt(a['labels'], w)}" for q, w in zip(a["queries"], a["weights"], strict=True))))
        f = st["ffn"]
        parts.append("ffn " + fmt(f["labels"], f["weights"][0]))
        if "msg" in st:
            m = st["msg"]
            parts.append("msg " + " / ".join(f"{q}: {fmt(m['labels'], w)}" for q, w in zip(m["queries"], m["weights"], strict=True)))
        lines.append(f"{_ink_step(st)}  " + " | ".join(parts))
    if d["out"]:
        lines.append("最后输出：" + fmt(d["out"]["labels"], d["out"]["weights"]))
    # 区分ごとのまとめ: MLP の入力が今の状態をどれだけ読むか
    for title, rows in _ink_groups(r.plan, d["steps"]):
        ws = [st["ffn"]["weights"][0][-1] for st in rows]
        lines.append(f"MLP 输入读取当前状态的权重（{title}）：平均 {np.mean(ws):.2f}、最小 {np.min(ws):.2f}、最大 {np.max(ws):.2f}")
    lines.append(f"保存：{d['path']}")
    return d, "\n".join(lines), 0


_INK_REGION = {"before": "重复之前", "loop": "重复之中", "after": "重复之后"}


def _ink_region_title(plan, reg: str, p: int = 0) -> str:
    if reg == "before":
        return f"{_INK_REGION[reg]}（第 0～{plan.core_start - 1} 层）"
    if reg == "after":
        return f"{_INK_REGION[reg]}（第 {plan.core_end}～{plan.n_stored - 1} 层）"
    return f"{_INK_REGION[reg]}（第 {plan.core_start}～{plan.core_end - 1} 层、第 {p} 次）"


def _ink_groups(plan, rows: list[dict]):
    """表を 繰り返しの前 / 繰り返しの中(回ごと)/ 繰り返しの後 に分ける。"""
    from .inkling_read import region
    keys = []
    for r in rows:
        k = (region(plan, r["step"]), plan.step(r["step"])["pass"])
        if k not in keys:
            keys.append(k)
    return [(_ink_region_title(plan, reg, p), [r for r in rows if (region(plan, r["step"]), plan.step(r["step"])["pass"]) == (reg, p)])
            for reg, p in keys]


@gne_command(inkling_app, "residuals", "inkling residuals")
def inkling_residuals_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                          name: Optional[str] = _INK_NAME):
    """残差の定義の比べ(読むだけ)。(a) 流れの部分和 l_out と、副層が実際に読む混ぜた入力(MLP の ffn_mix、attention の attn_mix。
    全体を見る層は Q・K・V 別、2 回目以降は繰り返しのゲートの後も)で、最後のトークンの A − B の方向を段ごとに作り、向きの近さ(cos)と
    分かれ方(半分で作った方向で残りの半分を測った差 ÷ 標準偏差)を並べる。同じ層の回どうしの向き、3 回目の方向に沿った各回の
    ヘッド・副層の書き込み、深さ方向の注意の重みの A 側と B 側の違い、繰り返しのメッセージの強さも出す。方向は保存するが、
    方向で押す・射影する機能は、どの定義にするか決まるまで止めたまま。"""
    import numpy as np

    from .inkling_read import study
    s, r = _ink_reader(c, holder)
    plan = r.plan
    A, B, nm = _ink_convs(spec, max_prompts)
    d = study(r, A, B)
    D = d.pop("directions")
    d["path"] = _ink_save(s, name or nm, "residuals", d, {f"d_{k}": v for k, v in D.items()})
    f = lambda x, fm="+.2f": "—" if x is None or x != x else format(x, fm)  # noqa: E731
    med = lambda xs: float(np.median(xs)) if xs else float("nan")  # noqa: E731
    lines = [f"残差定义比较（A {d['n_a']} 问、B {d['n_b']} 问，最后 token）。a = 流的部分和，ffn = MLP 读取的混合输入，"
             "Q/K/V = attention 读取的混合输入（SWA 层为 1 个），ffn'、Q' = 重复门控之后。分离度 = 用一半数据构建的方向测量另一半的"
             " A − B ÷ 标准差"]
    cols = [("l_out|ffn_mix", "a-ffn"), ("l_out|attn_mix_q", "a-Q"), ("ffn_mix|attn_mix_q", "ffn-Q"), ("attn_mix_q|attn_mix_k", "Q-K"),
            ("attn_mix_q|attn_mix_v", "Q-V"), ("ffn_mix|ffn_in", "ffn-ffn'"), ("attn_mix_q|attn_in_q", "Q-Q'")]
    lines.append("\n1. 方向接近度（cos）与分离度")
    for title, rows in _ink_groups(plan, d["steps"]):
        lines.append(f"[{title}]")
        for x in rows:
            cs = "  ".join(f"{lab} {f(x['cos'][k])}" for k, lab in cols if k in x["cos"])
            sp = " ".join(f"{lab} {f(x['sep'].get(v), '.1f')}" for v, lab in (("l_out", "a"), ("ffn_mix", "ffn"), ("attn_mix_q", "Q"))
                          if v in x["sep"])
            lines.append(f"  段 {x['step']:>2} 层 {x['layer']:>2}  {cs}  | 分离度 {sp}")
        lines.append(f"  中位数：cos a-ffn {f(med([x['cos']['l_out|ffn_mix'] for x in rows]))}、cos ffn-Q "
                     f"{f(med([x['cos'].get('ffn_mix|attn_mix_q') for x in rows if 'ffn_mix|attn_mix_q' in x['cos']]))}、分离度 a "
                     f"{f(med([x['sep']['l_out'] for x in rows]), '.1f')} / ffn {f(med([x['sep']['ffn_mix'] for x in rows]), '.1f')}")
    lines.append("\n2. 同一层各次重复之间的方向接近度（1-2 / 2-3 / 1-3）")
    for x in d["passes"]:
        lines.append(f"  层 {x['layer']:>2}  " + "  ".join(f"{lab} {'/'.join(f(v) for v in x[k])}"
                                                    for k, lab in (("l_out", "a"), ("ffn_mix", "ffn"), ("attn_mix_q", "Q"))))
    lines.append("\n3. 沿第 3 次重复方向（该层段）时各次写入的 A − B（注意力整体、整个 MLP；头仅列方向与第 3 次相反、"
                 "大小达到第 3 次最大值 1 成以上的）。方向 a = 流的部分和，b = MLP 读取的混合输入")
    for dn in ("a", "b"):
        n_opp = 0
        for x in [h for h in d["heads"] if h["direction"] == dn]:
            n_opp += len(x["opposite"])
            pp = "  ".join(f"第 {q['pass']} 次 attn {q['attn']:+.2f} ffn {q['ffn']:+.2f}" for q in x["passes"])
            op = ", ".join(f"第 {o['pass']} 次 H{o['head']} {o['value']:+.2f}（第 3 次 {o['pass3']:+.2f}）" for o in x["opposite"][:6])
            lines.append(f"  [{dn}] 层 {x['layer']:>2}  {pp}" + (f"  反向：{op}" + (" …" if len(x["opposite"]) > 6 else "") if op else ""))
        lines.append(f"  [{dn}] 反向头（第 1、2 次累计）：{n_opp}（层 {plan.width} × 头 {len(d['heads'][0]['passes'][0]['heads'])} × 2 次）")
    lines.append(f"  各头写入之和与 attn_out 的差（相对、最大值）：{f(d['head_sum_rel_max'], '.1e')}")
    lines.append("\n4. 深度方向注意力权重 A 侧与 B 侧的差异（权重差绝对值之和 ÷ 2。0 = 相同，1 = 完全不同）")
    for title, rows in _ink_groups(plan, d["mix"]):
        lines.append(f"[{title}]")
        for x in rows:
            parts = [f"{side} 最后 {x[f'{side}_last']['tv']:.3f} 整体 {x[f'{side}_all']['tv']:.3f}" for side in ("attn", "ffn", "msg")
                     if f"{side}_last" in x]
            lines.append(f"  段 {x['step']:>2}  " + "  ".join(parts))
        lines.append(f"  最大值：ffn 最后 {max(x['ffn_last']['tv'] for x in rows):.3f}、attn 最后 "
                     f"{max([x['attn_last']['tv'] for x in rows if 'attn_last' in x] or [0]):.3f}")
    lines.append("\n5. 重复消息的强度（第 2 次起，全部 token 平均）：‖gain ⊙ 消息‖ ÷ ‖混合输入‖ / ‖forget ⊙ 混合输入‖ ÷ ‖混合输入‖")
    for p in (2, 3):
        rows = [x for x in d["loop"] if x["pass"] == p]
        for step in sorted({x["step"] for x in rows}):
            xs = [x for x in rows if x["step"] == step]
            lines.append(f"  段 {step:>2}（层 {xs[0]['layer']}、第 {p} 次）  " + "  ".join(
                f"{x['ctrl']} {x['gain_msg_rel']:.3f} / {x['forget_rel']:.3f}" for x in xs))
        if rows:
            lines.append(f"  第 {p} 次平均：gain·消息 {np.mean([x['gain_msg_rel'] for x in rows]):.3f}、forget "
                         f"{np.mean([x['forget_rel'] for x in rows]):.3f}")
    lines.append(f"\n保存：{d['path']}（方向为 .npz）")
    return d, "\n".join(lines), 0


@gne_command(inkling_app, "conv", "inkling conv")
def inkling_conv_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                     steps: Optional[str] = typer.Option(None, "--steps", help="段（省略则为全部）"),
                     source: Optional[str] = typer.Option(None, "--from", help="用于取方向的 gne inkling residuals 结果名称（省略则为模板名称。没有则创建）"),
                     name: Optional[str] = _INK_NAME):
    """attention と MLP の書き込みから方向を除いたとき、短い畳み込みの後に方向の成分がどれだけ残るか(実際の活性で)。方向は段ごとの
    A − B で、a = 流れの部分和、b = MLP が読む混ぜた入力(gne inkling residuals の結果)。素直な射影と、今のトークンの倍率で直した
    射影を比べる。"""
    import numpy as np

    from .inkling_read import conv_leak, study
    s, r = _ink_reader(c, holder)
    plan = r.plan
    A, B, nm = _ink_convs(spec, max_prompts)
    src = s.store.root / "inkling" / s.meta.model_id / f"{source or nm}.residuals.npz"
    if src.exists():
        z = np.load(src)
        dirs = {"a": z["d_l_out"], "b": z["d_ffn_mix"]}
    else:
        D = study(r, A, B)["directions"]
        dirs = {"a": D["l_out"], "b": D["ffn_mix"]}
    d = conv_leak(r, A + B, dirs, steps=parse_layers(steps))
    d["directions_from"] = str(src) if src.exists() else "computed"
    d["path"] = _ink_save(s, name or nm, "conv", d)
    f = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    lines = ["短卷积后残留的方向分量（残留比例 = 投影后的分量 ÷ 原分量，均方）。直接 = 去除 r（当前 token 的倍率部分 + "
             "前序 token 的泄漏），校正 = 去除 normalize(g⊙r)。副作用 = 方向其他部分的变化 ÷ 写入大小。"
             f"方向：{d['directions_from']}"]
    for title, rows in _ink_groups(plan, d["rows"]):
        lines.append(f"[{title}]")
        for x in rows:
            lines.append(f"  段 {x['step']:>2} {x['kind']:4} [{x['direction']}]  直接 {f(x['left_naive'])}（当前 {f(x['left_naive_now'])} "
                         f"前序 {f(x['left_naive_past'])}）  校正 {f(x['left_corrected'])}  副作用 直接 {f(x['side_naive'])} "
                         f"校正 {f(x['side_corrected'])}  重算差 {x['recompute_rel']:.1e}")
    for kind in ("attn", "ffn"):
        for dn in ("a", "b"):
            xs = [x for x in d["rows"] if x["kind"] == kind and x["direction"] == dn]
            if xs:
                lines.append(f"{kind} [{dn}]：直接投影的残留比例 中位数 {np.median([x['left_naive'] for x in xs]):.3f}（最大 "
                             f"{np.max([x['left_naive'] for x in xs]):.3f}）、校正投影 {np.median([x['left_corrected'] for x in xs]):.3f}"
                             f"（最大 {np.max([x['left_corrected'] for x in xs]):.3f}）、副作用 直接 "
                             f"{np.median([x['side_naive'] for x in xs]):.3f} 校正 {np.median([x['side_corrected'] for x in xs]):.3f}")
    lines.append(f"保存：{d['path']}")
    return d, "\n".join(lines), 0


@gne_command(inkling_app, "chips-trial", "inkling chips-trial")
def inkling_chips_trial_cmd(c: Common, holder: dict,
                            spec: Path = typer.Option(Path(__file__).resolve().parent.parent / "configs" / "pipeline" / "pirate_tone.json",
                                                      "--spec", exists=True, help="含 user_prompts、system_a/b、validate 的模板"),
                            name: str = typer.Option("trial", "--name", help="结果写入 <root>/inkling/<model_id>/<名称>.chips/（重跑时跳过已完成的组）"),
                            ks: str = typer.Option("4,8,16,32", "--ks", help="注意力头组的大小"),
                            strengths: str = typer.Option("1,2,4,8", "--strengths", help="强度 s（所有部件相同）"),
                            whole_ks: str = typer.Option("2,4", "--whole-ks", help="注意力整体组的层数"),
                            whole_strengths: str = typer.Option("1,2,4", "--whole-strengths"),
                            gate: str = typer.Option("after", "--gate", help="第 2、3 次 MLP 输入：after（重复门控之后）/ before"),
                            keep_stream_start: bool = typer.Option(False, "--keep-stream-start", help="将流起始层（0、6、12、18）的 attention 也纳入候选"),
                            n_build: Optional[int] = typer.Option(None, "--n-build", help="用于方向和排序的提问数（省略则为全部）"),
                            n_val_a: int = typer.Option(30, "--n-val-a", help="A 侧回复数"),
                            n_val_b: int = typer.Option(15, "--n-val-b", help="B 侧回复数"),
                            n_kl: int = typer.Option(30, "--n-kl", help="测量中间值和最后 token KL 的提问数（各侧）"),
                            max_tokens: int = typer.Option(1024, "--max-tokens"),
                            all_kinds: bool = typer.Option(False, "--all-kinds", help="在仅注意力头的组之后，用同一网格追加包含整个 MLP、专家神经元的组"
                                                           "（hw = 头 + 注意力整体 + 整个 MLP，all = 再加神经元）"),
                            all_ks: str = typer.Option("8,16,32", "--all-ks", help="--all-kinds 组的大小"),
                            answer_check: bool = typer.Option(False, "--answer-check", help="最后，在思考之后的回答开头做一次校验"
                                                              "（第二个方向、投影延续方式、强组的思考）")):
    """[試し] Inkling 2 で、CHiPS の形の取り除き(ヘッド・attention 全体の書き込みから方向の成分を引く LoRA)が応答で効くかを、
    決まった格子(組の大きさ × 強さ)で確かめる。ふつうの機能ではない。方向は MLP が読む混ぜた入力(層 6〜17 は 3 回目)、射影は
    短い畳み込みの今のトークンの倍率で直した形。docs/inkling2.md の「CHiPS の試し」。"""
    import numpy as np

    from .inkling_chips import broken, candidates_all, region_of, trial, trial_all
    if gate not in ("after", "before"):
        raise GneError("BAD_ARGS", "--gate 必须为 after 或 before")
    s = holder["session"] = c.session()
    fl = lambda x: tuple(float(v) for v in x.split(",") if v.strip())  # noqa: E731
    il = lambda x: tuple(int(v) for v in x.split(",") if v.strip())  # noqa: E731
    out = s.store.root / "inkling" / s.meta.model_id / f"{name}.chips"
    res = trial(s, spec, out, ks=il(ks), strengths=fl(strengths), whole_ks=il(whole_ks), whole_strengths=fl(whole_strengths),
                gate=gate, skip_stream_start=not keep_stream_start, n_build=n_build, n_val_a=n_val_a, n_val_b=n_val_b, n_kl=n_kl,
                max_tokens=max_tokens, progress=c.progress)
    if all_kinds:
        res = trial_all(s, spec, out, ks=il(all_ks), strengths=fl(strengths), gate=gate, skip_stream_start=not keep_stream_start,
                        n_build=n_build, n_val_a=n_val_a, n_val_b=n_val_b, n_kl=n_kl, max_tokens=max_tokens, progress=c.progress)
    if answer_check:
        from .inkling_chips import answer_check as _answer_check
        res = _answer_check(s, spec, out, gate=gate, n_val_a=n_val_a, n_val_b=n_val_b, max_tokens=max_tokens, progress=c.progress)
    f = lambda x, fm=".2f": "—" if x is None or x != x else format(x, fm)  # noqa: E731
    cnt = lambda r, sd: (f"一致 {r[sd]['counts'].get('match', 0)}/{r[sd]['counts']['n']} 空 {r[sd]['counts']['empty']} "  # noqa: E731
                         f"重复 {r[sd]['counts']['loop']} 截断 {r[sd]['counts']['at_limit']}")
    lines = [f"[试运行] CHiPS 形式的移除（{res['config']['spec']}，方向为 MLP 输入、第 2/3 次为 {res['config']['gate']}，"
             f"流起始层的 attention {'排除' if res['config']['skip_stream_start'] else '也纳入'}）"]
    lines.append("排序（基准段中的 A − B 写入，前 16 个。括号内为第 1、2、3 次）：")
    pos = sorted([r for r in res["rank"] if r["head"] is not None and r["value"] > 0], key=lambda r: -r["value"])
    for r in pos[:16]:
        bp = " / ".join(f(r["by_pass"][k]) for k in sorted(r["by_pass"]) if k != "0")
        lines.append(f"  层 {r['layer']:>2} H{r['head']:<2} {r['value']:+.3f}" + (f"（{bp}）" if bp else ""))
    ra = res.get("rank_all")
    if ra:
        plan = s.weights.inkling
        lines.append(f"全部类型的排序：专家权重预处理 {ra['expert_q']['seconds']:.0f} 秒（q {ra['expert_q']['q_mb']:.0f} MB）、"
                     f"排序 {ra['seconds']:.0f} 秒、最大内存（RSS）{ra['max_rss_mb_after_rank']:.0f} MB。神经元之和与 MLP 写入的差 "
                     f"{ra['neuron_sum_vs_ffn_out_rel']['median']:.1e} / {ra['neuron_sum_vs_ffn_out_rel']['max']:.1e}")
        allc = candidates_all(plan, ra, ("head", "attn", "ffn", "neuron"), skip_stream_start=res["config"]["skip_stream_start"])
        for k in (8, 16, 32, 100):
            sub = allc[:k]
            kinds = {kk: sum(1 for r in sub if r["kind"] == kk) for kk in ("head", "attn", "ffn", "neuron")}
            regs = {rg: sum(1 for r in sub if region_of(plan, r["layer"]) == rg) for rg in ("loop", "after")}
            lines.append(f"  前 {k}：{kinds}、区域 {regs}")
        lines.append("  神经元集中度：" + "; ".join(f"{k} 专家 {v['experts']}、层 {v['layers']}、前 5 专家比例 {f(v['share_top5_experts'])}"
                                                for k, v in ra["concentration"].items()))
    for ck in res.get("ffn_lora_checks", []):
        lines.append(f"MLP 的 LoRA 校验：层 {ck['layer']}（{ck['type']}、倍率 {'有' if ck['has_scale'] else '无'}、"
                     f"{'整体' if ck['units'][0][1] == 'ffn' else '神经元'}、选中的 token {ck['n_tokens_selected']}/{ck['n_tokens']}）、"
                     f"卷积前 {ck['rel_pre']:.1e}、后 {ck['rel_post']:.1e}、r 分量变化 实测 {ck['r_change_measured']:+.3f} / "
                     f"公式 {ck['r_change_formula']:+.3f}、LoRA {ck['lora_bytes'] / 2**20:.2f} MB")
    lines.append(f"无干预：A {cnt(res['base'], 'A')}，B {cnt(res['base'], 'B')}")
    lines.append("组：残留差 = 改写后的 A − B ÷ 原始 A − B（最后混合输出、按区域的中位数），KL = 最后 token 的分布差")
    for k, r in res["sets"].items():
        if r.get("same_as"):
            lines.append(f"  {k:<22} 与 {r['same_as']} 相同的部件（不重跑）")
            continue
        kr = r["keep_by_region"]
        reg = " ".join(f"{x} {f(kr.get(x))}" for x in ("before", "pass1", "pass2", "pass3", "after"))
        rep = f"  A {cnt(r, 'A')}  B {cnt(r, 'B')}  损坏 {broken(r)}" if "A" in r else ""
        lines.append(f"  {k:<22} 输出 {f(r['keep_out'])}  [{reg}]  KL A {f(r['kl_a'], '.3f')} B {f(r['kl_b'], '.3f')}{rep}")
    lines.append(f"第 0～5 层与 18～23 层比较：目标缩减方式 {f(res.get('region_target_reduction'))}、选择的强度 {res.get('region_pick')}")
    lines.append(f"最佳组：{res.get('best')}，最差组：{res.get('worst')}")
    le = res.get("loop_effect")
    if le:
        for kind in ("attn", "msg"):
            b0, b1 = np.array(le["base"][kind]), np.array(le["best"][kind])
            lines.append(f"最佳组中的 {kind}（A − B，段 6～41）：第 1 次 {b0[6:18].sum():+.2f}→{b1[6:18].sum():+.2f}、"
                         f"第 2 次 {b0[18:30].sum():+.2f}→{b1[18:30].sum():+.2f}、第 3 次 {b0[30:42].sum():+.2f}→{b1[30:42].sum():+.2f}")
    ac = res.get("answer_check")
    if ac:
        lines.append("回答开头的校验：")
        if "dir_build" in ac:
            lines.append("  构建第二个方向的回复：" + "、".join(f"{sd} {v['with_answer']}/{v['n']}（回答开头中位数第 {v['answer_pos_median']:.0f} 个 token）"
                                                         for sd, v in ac["dir_build"].items()))
        if "cos_by_region" in ac:
            lines.append("  与最后提问 token 方向的 cos（按区域的中位数）：" + "、".join(f"{rg} {v['median']:+.2f}" for rg, v in ac["cos_by_region"].items())
                         + f"、最后输出 {ac['cos_out']:+.2f}")
        tr = ac.get("trajectory")
        if tr:
            lines.append(f"  最后提问 token 在方向上的投影 A − B（改写前的回复 A {tr['n']['A']}、B {tr['n']['B']}，按位置分隔）：")
            lines.append("    " + " | ".join(tr["buckets"]))
            for rg, v in tr["gap"].items():
                lines.append(f"    {rg}: " + " | ".join(f(v[b]) for b in tr["buckets"]))
        for key, row in (ac.get("reruns") or {}).items():
            for dname, d in row.items():
                parts = [f"{m}: 出力 {f(x['keep_out'])} 3 回目 {f(x['keep_by_region'].get('pass3'))}" for m, x in d.items() if m not in ("A", "B")]
                rep = f"  A {cnt(d, 'A')}  B {cnt(d, 'B')}" if "A" in d else ""
                lines.append(f"  {key} 在 {dname} 下：" + "; ".join(parts) + rep)
    lines.append(f"保存：{out}")
    return {k: v for k, v in res.items() if k != "rank"} | {"rank_top": pos[:32], "path": str(out)}, "\n".join(lines), 0


def _ink_trial_units(c: Common, s, trial: Optional[Path], name: str, set_key: Optional[str], units: Optional[str]):
    from .inkling_chips import units_of
    d = trial or (s.store.root / "inkling" / s.meta.model_id / f"{name}.chips")
    if not (d / "directions.npz").exists():
        raise GneError("BAD_ARGS", f"没有试运行结果：{d}", "请用 --name 或 --trial 指定 chips-trial 的输出")
    if units:
        us = json.loads(units)
    elif set_key:
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        if set_key not in res["sets"]:
            raise GneError("BAD_ARGS", f"组 {set_key!r} 不存在", "请指定 chips-trial 表中的组名")
        us = units_of(res["sets"][set_key])
    else:
        raise GneError("BAD_ARGS", "--set 或 --units 必须指定一项")
    return d, [[int(u[0]), str(u[1]), u[2], float(u[3])] for u in us]


_INK_TRIAL = typer.Option(None, "--trial", help="chips-trial 的输出文件夹（省略则从 --name 推导。用烘焙后的 GGUF 校验时需要）")
_INK_SET = typer.Option(None, "--set", help="chips-trial 的组名（例 all_k16_s2）")
_INK_UNITS = typer.Option(None, "--units", help='部件 JSON（[[层, "head"|"attn"|"ffn"|"neuron", 编号, 强度], ...]）')


@gne_command(inkling_app, "chips-bake", "inkling chips-bake")
def inkling_chips_bake_cmd(c: Common, holder: dict, out: Path = typer.Option(..., "--out", help="输出的 GGUF"),
                           name: str = typer.Option("trial", "--name"), trial: Optional[Path] = _INK_TRIAL,
                           set_key: Optional[str] = _INK_SET, units: Optional[str] = _INK_UNITS,
                           requant: str = typer.Option("auto", "--requant", help="要改写的张量类型：auto（默认。按原类型、原大小写入，"
                                                       "仅对编辑保留不足 1 成的张量使用 Q8_0）、keep（始终使用原类型）、q8_0、f16")):
    """[試し] chips-trial の組を GGUF に焼き込む(LoRA と同じ変化量。GPU は使わない)。層 6〜17 の重みは 3 回で共有なので、
    焼き込みも LoRA と同じく 3 回すべてに効く。専門家ごとの倍率(ffn_down_exps.scale)はそのままにし、変化量を倍率で割って入れる。"""
    from types import SimpleNamespace

    import numpy as np

    from .inkling_chips import bake, layer_refs
    s = holder["session"] = c.session()
    d, us = _ink_trial_units(c, s, trial, name, set_key, units)
    if Path(out).resolve() == Path(s.weights.path).resolve():
        raise GneError("BAD_ARGS", "输出与原始文件相同")
    z = np.load(d / "directions.npz")
    refs = layer_refs(s.weights.inkling, {k: z[k] for k in ("ffn_mix", "ffn_in", "out")}, "after")
    r = bake(SimpleNamespace(w=s.weights, plan=s.weights.inkling), us, refs, Path(out), requant=requant)
    lines = [f"[试运行] 烘焙：{r['path']}（{r['bytes'] / 2**30:.2f} GiB、原 {r['bytes_src'] / 2**30:.2f} GiB）"]
    for m in r["modified"]:
        lines.append(_inkling_bake_line(m))
    if any((m.get("edit_kept") or 1.0) < 0.9 for m in r["modified"]):
        lines.append("  注意：重新量化后存在编辑丢失 1 成以上的张量（可用 --requant q8_0 或 f16 重写）")
    lines.append(f"记录：{r['sidecar']}")
    return r, "\n".join(lines), 0


@gne_command(inkling_app, "chips-bake-check", "inkling chips-bake-check")
def inkling_chips_bake_check_cmd(c: Common, holder: dict,
                                 mode: str = typer.Option(..., "--mode", help="lora（原模型 + LoRA）、baked（烘焙后的 GGUF）、replies（仅回复）"),
                                 save: Path = typer.Option(..., "--save", help="写入测量值的 JSON"),
                                 against: Optional[Path] = typer.Option(None, "--against", help="要比较的 lora 侧 JSON"),
                                 name: str = typer.Option("trial", "--name"), trial: Optional[Path] = _INK_TRIAL,
                                 set_key: Optional[str] = _INK_SET, units: Optional[str] = _INK_UNITS,
                                 spec: Path = typer.Option(Path(__file__).resolve().parent.parent / "configs" / "pipeline" / "pirate_tone.json",
                                                           "--spec", exists=True),
                                 n_a: int = typer.Option(4, "--n-a"), n_b: int = typer.Option(2, "--n-b"),
                                 reply_tokens: int = typer.Option(256, "--reply-tokens"),
                                 recipe: Optional[Path] = typer.Option(None, "--recipe", help="gne heads pipeline 的配方（--mode lora。方向为配方方向）"),
                                 direction: Optional[Path] = typer.Option(None, "--direction", help="方向 .npz（gne heads pipeline 的方向。用烘焙后的 GGUF 测量时）")):
    """[試し] 焼き込みの確かめ。同じ組で、元のモデル + LoRA(--mode lora)と焼き込んだ GGUF(-m に焼き込んだもの、--mode baked)の
    中の値(各段の MLP の入力と最後に混ぜた出力の、方向への射影)と貪欲の応答を比べる。--mode replies は中の値を読めない
    llama.cpp(名前の patch なし)で読み込んで応答だけ。"""
    from .inkling_chips import bake_check, bake_compare
    if mode not in ("lora", "baked", "replies"):
        raise GneError("BAD_ARGS", "--mode 必须为 lora、baked 或 replies")
    s = holder["session"] = c.session()
    ds = None
    if recipe is not None:                                     # gne heads pipeline のレシピ: 方向はレシピの方向
        from .headproj import proj_heads
        from .inkling_pipeline import chips_unit
        rr = s.recipe(path=recipe)
        hs = [p for p in proj_heads(rr) if p.s]
        # 測る向きはレシピの既定の方向(残りから追加の合わせたレシピなら元の一括の方向)。LoRA はレシピのもの(いくつかの方向もまとめる)
        ds = s.direction_set(rr.default_direction or hs[0].direction)
        units = json.dumps([chips_unit(p) + [p.direction] for p in hs])
        lora_path = (s.lora_for(rr) or [[None]])[0][0] if mode == "lora" else None
    elif direction is not None:
        from .direction import DirectionSet
        ds = DirectionSet.load(direction)
    if mode != "lora" and not units and not set_key:          # 焼き込んだ GGUF の記録(<GGUF>.chips.json)の組
        side = Path(str(s.weights.path) + ".chips.json")
        if side.exists():
            units = json.dumps(json.loads(side.read_text(encoding="utf-8"))["units"])
    if ds is not None:
        d, us = None, [[int(u[0]), str(u[1]), u[2], float(u[3]), *(u[4:5])] for u in json.loads(units)]
    else:
        d, us = _ink_trial_units(c, s, trial, name, set_key, units)
    r = bake_check(s, d, us, spec, mode=mode, n_a=n_a, n_b=n_b, reply_tokens=reply_tokens, ds=ds,
                   lora_path=locals().get("lora_path"))
    r["model"] = Path(s.weights.path).name
    Path(save).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    g = r["greedy"]
    lines = [f"[试运行] 烘焙校验（{mode}，{Path(s.weights.path).name}）：回复 {len(g['tokens'])} 个、{g['n_tokens']} token、"
             f"{g['n_tokens'] / max(g['seconds'], 1e-9):.1f} token/秒"]
    if against:
        lo = json.loads(Path(against).read_text(encoding="utf-8"))
        if lo["units"] != r["units"]:
            raise GneError("BAD_ARGS", "要比较的 JSON 与组不同")
        cmp = bake_compare(s.weights.inkling, lo, r)
        r["compare"] = cmp
        Path(save).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        for rg, v in (cmp.get("proj_by_region") or {}).items():
            lines.append(f"  {rg}：差 ÷ LoRA 的移动（中位数）{v['diff_over_edit_median']:.3f}、差 ÷ 原值（最大）{v['diff_over_base_max']:.2e}、"
                         f"LoRA 的移动 ÷ 原值（中位数）{v['edit_over_base_median']:.3f}")
        if "out" in cmp:
            lines.append("  最后混合输出：差 ÷ LoRA 的移动 " + ", ".join(f"{x:.3f}" for x in cmp["out"]["diff_over_edit"]))
        gg = cmp["greedy"]
        lines.append(f"  贪心回复：相同 {gg['same']}/{gg['n']}、首个不同 token {gg['first_diff']}、长度 {gg['lens']}、"
                     f"速度 LoRA {gg['tok_per_s'][0]:.1f} / 本实现 {gg['tok_per_s'][1]:.1f} token/秒")
    lines.append(f"保存：{save}")
    return r, "\n".join(lines), 0


@gne_command(inkling_app, "experts", "inkling experts")
def inkling_experts_cmd(c: Common, holder: dict, spec: Path = _INK_SPEC, max_prompts: Optional[int] = _INK_MAX,
                        name: Optional[str] = _INK_NAME):
    """段ごとの専門家の選ばれ方(全トークン)と、繰り返しの層で同じトークンに回どうしが選んだ 8 個の重なり。"""
    import numpy as np

    from .inkling_read import experts
    s, r = _ink_reader(c, holder)
    A, B, nm = _ink_convs(spec, max_prompts)
    d = experts(r, A + B)
    d["path"] = _ink_save(s, name or nm, "experts", d)
    lines = [f"专家选择方式（{d['n_tokens']} 个 token）。5 成、9 成 = 占被选次数该比例的专家数量"]
    for st in d["steps"]:
        lines.append(f"{_ink_step(st)}  5 成 {st['n50']:>3}  9 成 {st['n90']:>3}  被选中 {st['n_used']:>3}  "
                     f"最大权重的平均 {st['w_max_mean']:.2f}")
    lines.append("同一 token 各次重复选择的专家重叠（共同数 ÷ 8）：" + "; ".join(
        f"层 {x['layer']} {x['passes'][0]}-{x['passes'][1]} {x['mean']:.2f}" for x in d["overlap"]))
    lines.append(f"保存：{d['path']}")
    return d, "\n".join(lines), 0


if __name__ == "__main__":
    app()
