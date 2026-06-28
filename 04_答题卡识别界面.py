from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from omr_utils import format_answers, process_answer_card


DEFAULT_IMAGE = Path("b9a8bcd8598ea4a32d4049c6a5770503.jpg")


def format_report(fields: dict[str, str], result: dict[str, object]) -> str:
    answers = result.get("answers", {})
    return (
        f"学校：{fields.get('学校', '')}\n"
        f"姓名：{fields.get('姓名', '')}\n"
        f"学号：{fields.get('学号', '')}\n"
        f"座位号：{fields.get('座位号', '')}\n"
        f"科目：{result.get('subject', '未识别')}\n"
        f"准考证号：{result.get('exam_number', '')}\n"
        "答案识别结果：\n"
        f"{format_answers(answers)}"
    )


class AnswerCardApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("答题卡识别系统")
        self.geometry("1180x760")
        self.minsize(980, 640)

        self.result: dict[str, object] | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.fields: dict[str, tk.StringVar] = {
            "学校": tk.StringVar(),
            "姓名": tk.StringVar(),
            "学号": tk.StringVar(),
            "座位号": tk.StringVar(),
        }

        self._build_ui()
        if DEFAULT_IMAGE.exists():
            self.load_image(DEFAULT_IMAGE)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=3)
        root.columnconfigure(1, weight=2)
        root.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(root)
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        ttk.Button(toolbar, text="选择答题卡图片", command=self.choose_image).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="重新识别", command=self.reprocess).pack(side=tk.LEFT, padx=8)
        self.status = tk.StringVar(value="请选择或识别答题卡图片")
        ttk.Label(toolbar, textvariable=self.status).pack(side=tk.LEFT, padx=12)

        left = ttk.Frame(root)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.preview = ttk.Label(left, anchor="center")
        self.preview.grid(row=0, column=0, sticky="nsew")

        right = ttk.Frame(root)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        info = ttk.LabelFrame(right, text="考生信息")
        info.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        info.columnconfigure(1, weight=1)
        for row, name in enumerate(self.fields):
            ttk.Label(info, text=f"{name}：").grid(row=row, column=0, sticky="w", padx=8, pady=6)
            ttk.Entry(info, textvariable=self.fields[name]).grid(row=row, column=1, sticky="ew", padx=8, pady=6)

        summary = ttk.LabelFrame(right, text="自动识别")
        summary.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        summary.columnconfigure(1, weight=1)
        self.subject_var = tk.StringVar(value="-")
        self.exam_var = tk.StringVar(value="-")
        self.count_var = tk.StringVar(value="-")
        for row, (label, var) in enumerate((("科目", self.subject_var), ("准考证号", self.exam_var), ("答案数量", self.count_var))):
            ttk.Label(summary, text=f"{label}：").grid(row=row, column=0, sticky="w", padx=8, pady=5)
            ttk.Label(summary, textvariable=var).grid(row=row, column=1, sticky="w", padx=8, pady=5)

        output_box = ttk.LabelFrame(right, text="输出结果")
        output_box.grid(row=2, column=0, sticky="nsew")
        output_box.rowconfigure(0, weight=1)
        output_box.columnconfigure(0, weight=1)
        self.output = tk.Text(output_box, wrap="none", height=18)
        self.output.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(output_box, orient=tk.VERTICAL, command=self.output.yview)
        yscroll.grid(row=0, column=1, sticky="ns")
        self.output.configure(yscrollcommand=yscroll.set)

    def choose_image(self) -> None:
        filename = filedialog.askopenfilename(
            title="选择答题卡图片",
            filetypes=(("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")),
        )
        if filename:
            self.load_image(Path(filename))

    def reprocess(self) -> None:
        path = getattr(self, "current_path", None)
        if path is None:
            messagebox.showinfo("提示", "请先选择答题卡图片")
            return
        self.load_image(path)

    def load_image(self, path: Path) -> None:
        try:
            self.current_path = path
            self.result = process_answer_card(path)
        except Exception as exc:
            messagebox.showerror("识别失败", str(exc))
            return

        debug_path = Path(self.result["answer_debug_path"])
        self._show_image(debug_path)
        self.subject_var.set(str(self.result.get("subject", "未识别")))
        self.exam_var.set(str(self.result.get("exam_number", "")))
        for name, value in self.result.get("student_info", {}).items():
            if name in self.fields:
                self.fields[name].set(str(value))
        answers = self.result.get("answers", {})
        self.count_var.set(str(len(answers)))
        self.status.set(f"已识别：{path.name}，七个板块已保存到 outputs/regions")
        self.refresh_report()

    def _show_image(self, path: Path) -> None:
        image = Image.open(path)
        image.thumbnail((700, 700))
        self.photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo)

    def refresh_report(self) -> None:
        if self.result is None:
            return
        fields = {name: var.get() for name, var in self.fields.items()}
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, format_report(fields, self.result))


if __name__ == "__main__":
    app = AnswerCardApp()
    for var in app.fields.values():
        var.trace_add("write", lambda *_args: app.refresh_report())
    app.mainloop()
