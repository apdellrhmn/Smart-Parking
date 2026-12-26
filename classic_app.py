"""Local PKLot viewer. Run with python app.py."""
from pathlib import Path
import os,sys
os.chdir(Path(__file__).resolve().parent)
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from PIL import Image,ImageTk
from main_pipeline import process_frame
from inference import demo_layout

samples=sorted(Path("data/own_samples").glob("*.jpg"))
methods={"CNN 32":"cnn32","HOG + SVM":"classical","MobileNetV2 0.5":"mobile32","YOLOv8n (ONNX)":"yolo"}
def analyze(path,camera,method,extended=True):
    frame=cv2.imdecode(np.fromfile(path,np.uint8),1)
    if frame is None:raise ValueError("Cannot open image")
    layout=demo_layout(path,frame,"slots/"+camera+".json",extended)
    return process_frame(frame,layout,methods[method])

def main():
    root=tk.Tk()
    if '--check' in sys.argv:root.withdraw()
    root.title("Smart Parking | PKLot")
    navy="#0c1b2c"
    root.configure(bg=navy)
    root.geometry("1080x750")
    def label(text,size,color):
        obj=tk.Label(root,text=text,font=("Segoe UI",size,"bold"),bg=navy,fg=color)
        obj.pack(pady=6)
        return obj
    label("Smart Parking   /   Occupancy detection",18,"white")
    bar=ttk.Frame(root,padding=8);bar.pack()
    paths={p.stem:p for p in samples}
    def menu(values,width):
        c=ttk.Combobox(bar,values=list(values),state="readonly",width=width)
        c.pack(side="left",padx=4);c.current(0);return c
    scene=menu(paths,35);scene.current(2)
    camera=menu(["pucpr","ufpr04","ufpr05"],9)
    model=menu(methods,29)
    settings=ttk.Frame(root,padding=(8,3))
    settings.pack(pady=(5,0))
    extended=tk.BooleanVar(value=True)
    switch=ttk.Checkbutton(settings, text="Extended PUCPR (302 spaces)",
                           variable=extended, command=lambda: reset())
    switch.pack(side="left",padx=5)
    detail=ttk.Label(settings,text="")
    detail.pack(side="left",padx=6)
    def update_map_label():
        active=camera.get()=="pucpr"
        switch.config(state="normal" if active else "disabled")
        if active:
            msg="100 original + 202 additional" if extended.get() else "Original study map (100)"
        else:
            msg="Original camera map"
        detail.config(text=msg)
    status=label("Choose a frame and its matching camera",14,"#65e5bf")
    preview=label("",10,"white")
    label("Green = available     /     Red = occupied     /     Predictions only",10,"#b0c8de")
    pool=ThreadPoolExecutor(1)
    output=[]
    def show(frame):
        im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        im.thumbnail((min(root.winfo_screenwidth()-80,990),max(250,min(500,root.winfo_screenheight()-335))))
        preview.photo=ImageTk.PhotoImage(im);preview.config(image=preview.photo)
    def change(event=None):
        p=paths[scene.get()];prefix=p.stem.split('_')[0].lower()
        if prefix in camera['values']:camera.set(prefix)
        update_map_label()
        output.clear();save.config(state='disabled')
        f=cv2.imdecode(np.fromfile(p,np.uint8),1)
        if f is not None:show(f)
        else:preview.config(image='')
        status.config(text="Confirm the camera layout, then click Analyze")
    def browse():
        s=filedialog.askopenfilename(filetypes=[("Full parking frame","*.jpg *.jpeg *.png")])
        if s:
            paths[s]=Path(s);scene.config(values=list(paths));scene.set(s);change()
    def export():
        s=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png")])
        if s:cv2.imencode(".png",output[0])[1].tofile(s)
    def start():
        for c in bar.winfo_children():c.config(state="disabled")
        status.config(text="Analyzing parking spaces...")
        switch.config(state="disabled")
        detail.config(text="Please wait")
        task=pool.submit(analyze,paths[scene.get()],camera.get(),model.get(),extended.get())
        def finish():
            if not task.done():root.after(80,finish);return
            for c in bar.winfo_children():c.config(state="readonly" if isinstance(c,ttk.Combobox) else "normal")
            update_map_label()
            try:
                frame,r=task.result();show(frame);output[:]=[frame]
                if "added" in r:
                    detail.config(text="Available    Original {original[empty]} / 100     Added {added[empty]} / 202".format(**r))
                status.config(text="Available  {empty}      /      Occupied  {occupied}      /      Total  {total}".format(**r))
            except Exception as exc:
                status.config(text="Check the frame and camera");save.config(state="disabled")
                if '--check' in sys.argv:print(exc)
                else:messagebox.showerror("Analysis failed",str(exc))
            if '--check' in sys.argv:root.destroy()
        finish()
    for title,func in [('Open',browse),('Analyze',start),('Save PNG',export)]:
        save=ttk.Button(bar,text=title,command=func);save.pack(side='left',padx=2)
    for c in (scene,camera,model):c.bind("<<ComboboxSelected>>",change if c==scene else lambda e:reset())
    def reset():
        keep=camera.get();change();camera.set(keep);update_map_label()
    change()
    if '--check' in sys.argv:root.after(50,start)
    root.mainloop()
    pool.shutdown()
    if '--check' in sys.argv:assert output
if __name__=="__main__":main()
