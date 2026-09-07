import tkinter as tk
import colorsys

def hsv_opencv_to_rgb_hex(h, s, v):
    """将 OpenCV HSV (h:0-179, s:0-255, v:0-255) 转换为十六进制颜色"""
    # 归一化到 colorsys 所需范围
    r, g, b = colorsys.hsv_to_rgb(h / 179.0, s / 255.0, v / 255.0)
    return '#{:02x}{:02x}{:02x}'.format(int(r * 255), int(g * 255), int(b * 255))

def update_color_from_sliders(event=None):
    h = int(h_slider.get())
    s = int(s_slider.get())
    v = int(v_slider.get())
    # 同步输入框
    h_entry_var.set(str(h))
    s_entry_var.set(str(s))
    v_entry_var.set(str(v))
    # 更新色块
    hex_color = hsv_opencv_to_rgb_hex(h, s, v)
    color_preview.config(bg=hex_color)
    # 显示 RGB
    r, g, b = colorsys.hsv_to_rgb(h / 179.0, s / 255.0, v / 255.0)
    rgb_label.config(text=f"RGB: ({int(r*255)}, {int(g*255)}, {int(b*255)})")

def update_color_from_entry():
    try:
        h = int(float(h_entry_var.get()))
        s = int(float(s_entry_var.get()))
        v = int(float(v_entry_var.get()))
        # 钳制到有效范围
        h = max(0, min(179, h))
        s = max(0, min(255, s))
        v = max(0, min(255, v))
        h_slider.set(h)
        s_slider.set(s)
        v_slider.set(v)
        update_color_from_sliders()
    except ValueError:
        pass

# 主窗口
root = tk.Tk()
root.title("OpenCV HSV 调节器 (H:0-179, S:0-255, V:0-255)")

h_entry_var = tk.StringVar(value="0")
s_entry_var = tk.StringVar(value="255")
v_entry_var = tk.StringVar(value="255")

# H
tk.Label(root, text="H (0-179)").grid(row=0, column=0, sticky='w')
h_slider = tk.Scale(root, from_=0, to=179, orient=tk.HORIZONTAL,
                    length=300, command=update_color_from_sliders)
h_slider.set(0)
h_slider.grid(row=0, column=1, padx=5, pady=5)
h_entry = tk.Entry(root, textvariable=h_entry_var, width=5)
h_entry.grid(row=0, column=2, padx=5)
h_entry.bind('<Return>', lambda e: update_color_from_entry())
h_entry.bind('<FocusOut>', lambda e: update_color_from_entry())

# S
tk.Label(root, text="S (0-255)").grid(row=1, column=0, sticky='w')
s_slider = tk.Scale(root, from_=0, to=255, orient=tk.HORIZONTAL,
                    length=300, command=update_color_from_sliders)
s_slider.set(255)
s_slider.grid(row=1, column=1, padx=5, pady=5)
s_entry = tk.Entry(root, textvariable=s_entry_var, width=5)
s_entry.grid(row=1, column=2, padx=5)
s_entry.bind('<Return>', lambda e: update_color_from_entry())
s_entry.bind('<FocusOut>', lambda e: update_color_from_entry())

# V
tk.Label(root, text="V (0-255)").grid(row=2, column=0, sticky='w')
v_slider = tk.Scale(root, from_=0, to=255, orient=tk.HORIZONTAL,
                    length=300, command=update_color_from_sliders)
v_slider.set(255)
v_slider.grid(row=2, column=1, padx=5, pady=5)
v_entry = tk.Entry(root, textvariable=v_entry_var, width=5)
v_entry.grid(row=2, column=2, padx=5)
v_entry.bind('<Return>', lambda e: update_color_from_entry())
v_entry.bind('<FocusOut>', lambda e: update_color_from_entry())

# 预览
color_preview = tk.Label(root, width=20, height=10, relief=tk.SUNKEN)
color_preview.grid(row=3, column=0, columnspan=3, pady=10)

rgb_label = tk.Label(root, text="RGB: (0, 0, 0)")
rgb_label.grid(row=4, column=0, columnspan=3)

update_color_from_sliders()
root.mainloop()