"""Smart Parking desktop viewer. Run python app.py after installing requirements-demo.txt."""
from pathlib import Path
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from PIL import Image,ImageTk
import cv2
import numpy as np
from wide import ROOT, samples, read_image, draw, counts, layout, validate
from analyze_photo import analyze
from camera import row_polygons

BG="#09182a"
BAR="#142b40"
MINT="#6ee7c3"
WHITE="#f3f7fc"


class Viewer:
    def __init__(self, window):
        self.root=window
        window.title("Smart Parking   /   Full scene")
        window.geometry(f"{min(1300,window.winfo_screenwidth()-55)}x{min(880,window.winfo_screenheight()-95)}")
        window.configure(bg=BG)
        self.worker=ThreadPoolExecutor(1)
        self.cache=json.loads((ROOT/"report/wide/scenes.json").read_text())
        self.photos=samples()
        self.busy=False
        self.editing=False
        self.output=None
        self.map=None
        self.controls=[]
        def panel():
            w=tk.Frame(window,bg=BG)
            w.pack(pady=4,fill="x",padx=14)
            return w
        self.panel=panel
        def button(box,text,action,primary=False,register=True):
            obj=tk.Button(box,text=text,command=action,font=("Segoe UI",10,"bold"),
                          bg=MINT if primary else BAR,fg=BG if primary else WHITE,
                          activebackground="#3884a4",activeforeground=WHITE,
                          padx=11,pady=5,relief="flat",cursor="hand2",bd=0)
            obj.pack(side="left",padx=3)
            if register:self.controls.append(obj)
            return obj
        def combo(box,items,width,action,stretch=False):
            c=ttk.Combobox(box,values=items,state="readonly",width=width,font=("Segoe UI",10))
            c.pack(side="left",padx=4,ipady=3,expand=stretch,fill="x" if stretch else "none")
            c.current(0)
            c.bind("<<ComboboxSelected>>",lambda e:action())
            self.controls.append(c)
            return c
        def label(box,text,color=WHITE,size=10):
            return tk.Label(box,text=text,bg=BG,fg=color,font=("Segoe UI",size,"bold"))
        top=panel()
        label(top,"Smart Parking",WHITE,18).pack(side="left")
        label(top,"   /   FULL SCENE",MINT).pack(side="left")
        self.note=label(top,"", "#b5cbdf")
        self.note.pack(side="right")
        bar=panel()
        self.filter=combo(bar,["All photos","PUCPR","UFPR04","UFPR05","Full frames","Cloudy","Rainy","Sunny"],12,self.filter_photos)
        button(bar,"<",lambda:self.step(-1))
        self.scene=combo(bar,[""],28,self.select,True)
        button(bar,">",lambda:self.step(1))
        button(bar,"Open photo",self.open_photo)
        button(bar,"Analyze",self.start,True)
        self.export_button=button(bar,"Save PNG",self.export)
        mode=panel()
        self.view=combo(mode,["Combined","Vehicles","Spaces","Original"],11,self.render)
        button(mode,"Edit spaces",self.edit)
        button(mode,"Load map",self.load_map)
        button(mode,"Save map",self.save_map)
        button(mode,"Fit",self.fit)
        self.stat=label(mode,"",MINT,11)
        self.stat.pack(side="right",padx=5)
        self.editor=tk.Frame(window,bg=BG)
        for title,cmd in [("Add line suggestions",self.adopt),("Undo",self.undo),("Clear",self.clear),("Apply & analyze",self.apply),("Cancel",self.cancel)]:
            button(self.editor,title,cmd,title=="Apply & analyze",False)
        self.hint=label(self.editor,"",MINT)
        self.hint.pack(side="left")
        foot=panel()
        foot.pack_forget()
        foot.pack(side="bottom",fill="x",padx=14,pady=6)
        for text,color in [("Free","#69ec88"),("Occupied","#ff8686"),("Review / candidate","#ffc055"),
                           ("Vehicle","#52d8ff"),("Possible curb vehicle","#e9a0fa")]:
            label(foot,"● "+text+"   ",color,9).pack(side="left")
        label(foot,"Wheel to zoom  •  Drag to pan","#a4bed1",9).pack(side="right")
        self.message=label(window,"","#c7dbef",10)
        self.message.pack(side="bottom",pady=2)
        self.canvas=tk.Canvas(window,bg="#06121e",highlightthickness=0)
        self.canvas.pack(expand=True,fill="both",padx=16,pady=3)
        self.canvas.bind("<Configure>",lambda e:self.fit())
        self.canvas.bind("<MouseWheel>",self.wheel)
        self.canvas.bind("<Button-1>",self.click)
        self.canvas.bind("<B1-Motion>",self.pan)
        self.canvas.bind("<Button-3>",self.remove)
        self.canvas.bind("<Motion>",self.hover)
        self.image=None
        self.zoom=1
        self.filter_photos("ufpr04_sunny_2012-12-07_17-12-25.jpg")
        window.protocol("WM_DELETE_WINDOW",self.close)

    def close(self):
        self.worker.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()

    def filter_photos(self,initial=None):
        which=self.filter.get().lower()
        self.visible=[p for p in self.photos if which=="all photos" or
                      (which=="full frames" and p.parent.name=="own_samples") or
                      which in p.name.lower()]
        names=[p.name for p in self.visible]
        self.scene.configure(values=names)
        self.scene.current(names.index(initial) if initial in names else 0)
        self.select()

    def step(self,n):
        self.scene.current((self.scene.current()+n)%len(self.visible))
        self.select()

    def select(self):
        path=self.visible[self.scene.current()]
        self.open(path, True)

    def open_photo(self):
        chosen=filedialog.askopenfilename(filetypes=[("Photos","*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")])
        if chosen:
            self.scene.set(Path(chosen).name)
            self.open(Path(chosen),False)

    def open(self,path,bundled):
        try:
            frame=read_image(path)
        except Exception as e:
            messagebox.showerror("Cannot open photo",str(e))
            return
        self.path=path
        self.frame=frame
        self.output=None
        self.map=None
        self.custom=None
        self.view.current(0)
        self.zoom=1
        self.tx=self.ty=0
        rec=self.cache.get(path.name)
        if bundled and rec and hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256']:
            self.output=rec
            self.map=layout(rec['layout'])
            self.note.config(text=f"Saved preview   /   {self.scene.current()+1} of {len(self.visible)}")
            self.render()
        else:
            self.render()
            self.start()

    def enable(self,on):
        for c in self.controls:
            c.configure(state=("readonly" if isinstance(c,ttk.Combobox) else "normal") if on else "disabled")

    def start(self):
        if self.busy:return
        self.busy=True
        self.enable(False)
        self.note.config(text="Analyzing full photo…")
        self.message.config(text="Checking camera position, vehicles and mapped spaces")
        job=self.worker.submit(analyze,self.path,self.custom)
        def finish():
            if not job.done():
                self.root.after(65,finish)
                return
            self.busy=False
            self.enable(True)
            try:
                self.frame,self.output,self.map=job.result()
                self.note.config(text="Live analysis   /   "+self.output["layout"])
                self.render()
            except Exception as exc:
                self.note.config(text="Analysis failed")
                if "--check" in sys.argv:print(exc)
                else:messagebox.showerror("Analysis",str(exc))
            if "--check" in sys.argv:
                self.passed=(job.exception() is None and self.output is not None and len(self.output["slots"])==43)
                self.close()
        finish()

    def render(self):
        if self.editing:return
        self.output_image=self.frame.copy()
        if self.output is not None:
            r=self.output
            self.output_image=draw(self.frame,r,self.view.get())
            if r["slots"]:
                stat="Free {free}    Occupied {busy}    Review {review}".format(**counts(r))
                self.stat.config(text=stat+"    Total "+str(len(r["slots"])))
                self.description=f'{len(r["boxes"])} vehicle detections across the frame. Separate from space counts.   /   '+r["layout"]
            else:
                self.stat.config(text="Vehicle detections    "+str(len(r["boxes"])))
                self.description=f'New view   /   {len(r.get("suggestions",[]))} possible bays. Check them in Edit spaces before counting.'
        else:
            self.stat.config(text="")
            self.description="Choose Analyze to process this photo"
        self.message.config(text=self.description)
        self.image=Image.fromarray(cv2.cvtColor(self.output_image,cv2.COLOR_BGR2RGB))
        self.paint()

    def fit(self):
        self.zoom=1
        self.tx=self.ty=0
        self.paint()

    def paint(self):
        if self.image is None:return
        c=self.canvas
        W,H=max(1,c.winfo_width()),max(1,c.winfo_height())
        w,h=self.image.size
        self.scale=max(.0001,min(W/w,H/h)*self.zoom)
        self.tx=float(np.clip(self.tx,-max(0,(w*self.scale-W)/2),max(0,(w*self.scale-W)/2)))
        self.ty=float(np.clip(self.ty,-max(0,(h*self.scale-H)/2),max(0,(h*self.scale-H)/2)))
        self.x=(W-w*self.scale)/2+self.tx
        self.y=(H-h*self.scale)/2+self.ty
        rect=(max(0,int(-self.x/self.scale)),max(0,int(-self.y/self.scale)),
              min(w,int((W-self.x)/self.scale)+1),min(h,int((H-self.y)/self.scale)+1))
        crop=self.image.crop(rect)
        size=tuple(max(1,round(z*self.scale)) for z in crop.size)
        self.tkimage=ImageTk.PhotoImage(crop.resize(size,Image.Resampling.BILINEAR))
        c.delete("all")
        c.create_image(self.x+rect[0]*self.scale,self.y+rect[1]*self.scale,anchor="nw",image=self.tkimage)
        if self.editing:
            for slot in self.draft["slots"]:
                c.create_polygon(*[v for x,y in slot['polygon'] for v in
                                   (self.x+x*self.scale,self.y+y*self.scale)],outline="#54ffda",width=2,fill="")
            for a,b in self.points:
                x,y=self.x+a*self.scale,self.y+b*self.scale
                c.create_oval(x-4,y-4,x+4,y+4,fill="orange")
            self.hint.config(text=f'  {len(self.draft["slots"])} spaces   /   {len(self.points)} of 4 corners')

    def pos(self,e):
        return round((e.x-self.x)/self.scale),round((e.y-self.y)/self.scale)

    def wheel(self,e):
        target=max(1,min(7,self.zoom*(1.22 if e.delta>0 else 1/1.22)))
        factor=target/self.zoom
        self.tx=self.tx*factor+(1-factor)*(e.x-self.canvas.winfo_width()/2)
        self.ty=self.ty*factor+(1-factor)*(e.y-self.canvas.winfo_height()/2)
        self.zoom=target
        self.paint()

    def hover(self,e):
        if self.busy or self.editing or self.output is None:return
        pos=self.pos(e)
        if self.view.get() in ("Combined","Spaces"):
            for s in self.output["slots"]:
                if cv2.pointPolygonTest(np.float32(s["polygon"]),pos,False)>=0:
                    self.message.config(text=f'Space {s["id"]}   /   {s["status"].upper()}    •    CNN occupied score {s["cnn"]:.0%}    •    MobileNet {s["mobile"]:.0%}')
                    return
        self.message.config(text=self.description)

    def pan(self,e):
        if not self.editing and hasattr(self,"drag"):
            x,y,dx,dy=self.drag
            self.tx,self.ty=dx+e.x-x,dy+e.y-y
            self.paint()

    def click(self,e):
        self.drag=(e.x,e.y,self.tx,self.ty)
        if not self.editing:return
        x,y=self.pos(e)
        if not (0<=x<self.image.width and 0<=y<self.image.height):return
        self.points.append((x,y))
        self.paint()
        if len(self.points)==4:
            n=simpledialog.askinteger("Divide row","Number of spaces along the first edge",minvalue=1,maxvalue=80,initialvalue=1)
            try:
                if n:self.append(row_polygons(self.points,n))
            except ValueError as exc:messagebox.showwarning("Corners",str(exc))
            self.points=[]
            self.paint()

    def edit(self):
        self.enable(False)
        self.editing=True
        self.draft=copy.deepcopy(self.map or dict(image_size=list(self.image.size),slots=[]))
        self.history=[]
        self.points=[]
        self.editor.pack(before=self.canvas,padx=12,pady=3)
        self.message.config(text="Click four corners in order. First edge spans the whole row. Right-click removes a space.")
        self.image=Image.fromarray(cv2.cvtColor(self.frame,cv2.COLOR_BGR2RGB))
        self.fit()

    def append(self,polys):
        if not polys:return
        prev=self.draft["slots"]
        start=max([s["id"] for s in prev]+[0])+1
        more=[dict(id=start+k,polygon=p,added=True) for k,p in enumerate(polys) if p not in [s["polygon"] for s in prev]]
        if more:
            self.history.append(prev)
            self.draft["slots"]=prev+more
        self.paint()

    def adopt(self):
        hints=(self.output or {}).get("suggestions",[])
        if not hints:
            messagebox.showinfo("Painted lines","No new line candidates. Click four corners to add a row.")
        else:self.append(hints)

    def remove(self,e):
        if not self.editing:return
        old=self.draft["slots"]
        for s in reversed(old):
            if cv2.pointPolygonTest(np.float32(s["polygon"]),self.pos(e),False)>=0:
                self.history.append(old)
                self.draft["slots"]=[t for t in old if t is not s]
                self.paint()
                break

    def undo(self):
        if self.points:self.points.pop()
        elif self.history:self.draft["slots"]=self.history.pop()
        self.paint()

    def clear(self):
        self.history.append(self.draft["slots"])
        self.draft["slots"]=[]
        self.points=[]
        self.paint()

    def cancel(self):
        self.editing=False
        self.editor.pack_forget()
        self.enable(True)
        self.render()

    def apply(self):
        if not self.draft["slots"] or self.points:
            messagebox.showinfo("Map","Finish a row or undo any incomplete points first.")
            return
        self.custom=self.draft
        self.cancel()
        self.view.current(0)
        self.start()

    def save_map(self):
        if not self.map or not self.map["slots"]:
            messagebox.showinfo("Map","Use Edit spaces to mark at least one row first.")
            return
        name=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("Camera map","*.json")])
        if name:Path(name).write_text(json.dumps(self.map,indent=2))

    def load_map(self):
        name=filedialog.askopenfilename(filetypes=[("Camera map","*.json")])
        if name:
            try:
                self.custom=validate(json.loads(Path(name).read_text(encoding="utf-8-sig")),self.frame)
                self.view.current(0)
                self.start()
            except Exception as e:messagebox.showerror("Map error",str(e))

    def export(self):
        name=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG image","*.png")])
        if name:cv2.imencode(".png",self.output_image)[1].tofile(name)


if __name__=="__main__":
    cv2.setNumThreads(5)
    root=tk.Tk()
    if "--check" in sys.argv:root.withdraw()
    viewer=Viewer(root)
    if "--check" in sys.argv:
        viewer.edit()
        viewer.clear()
        viewer.undo()
        viewer.cancel()
        root.after(50,viewer.start)
    root.mainloop()
    if "--check" in sys.argv:assert viewer.passed

