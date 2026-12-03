"""Локальная учебная экспертная система. Tkinter, без сетевых запросов."""
import tkinter as tk
from tkinter import ttk
from constants import SYMPTOMS,LABELS,WARNING
from engine import InferenceEngine

BG='#edf2f7'; INK='#142b40'; BLUE='#176b78'; MUTED='#53677a'; WHITE='#ffffff'
class Application(ttk.Frame):
    def __init__(self, master, engine=None):
        super().__init__(master,padding=(24,18),style='Main.TFrame')
        self.engine=engine if engine is not None else InferenceEngine()
        self.temperature=tk.StringVar(master);self.flags={k:tk.BooleanVar(master) for k in SYMPTOMS};self.error=tk.StringVar(master)
        self.last_result=None
        self.pack(fill='both',expand=True)
        style=ttk.Style(master);style.theme_use('clam')
        style.configure('Main.TFrame',background=BG);style.configure('Card.TFrame',background=WHITE)
        style.configure('TLabel',background=BG,foreground=INK,font=('Segoe UI',11));style.configure('Card.TLabel',background=WHITE,foreground=INK)
        style.configure('Card.TCheckbutton',background=WHITE,foreground=INK,font=('Segoe UI',11));style.map('Card.TCheckbutton',background=[('active',WHITE)])
        style.configure('Action.TButton',font=('Segoe UI',11,'bold'),padding=(14,6),background=BLUE,foreground=WHITE);style.map('Action.TButton',background=[('active','#12535e')])
        style.configure('TButton',font=('Segoe UI',10),padding=(10,5));style.configure('TEntry',padding=6)
        ttk.Label(self,text='DIAGNOSIS AI  /  ЭКСПЕРТНАЯ СИСТЕМА',foreground=BLUE,font=('Segoe UI',10,'bold')).pack(anchor='w')
        ttk.Label(self,text='Диагностика по симптомам',font=('Segoe UI',25,'bold')).pack(anchor='w',pady=(4,0))
        ttk.Label(self,text='Учебный прототип • 4 категории • OWL + 10 правил • Яшков П. А., ИИ-26',foreground=MUTED).pack(anchor='w',pady=(2,10))
        self.warning=ttk.Label(self,text=WARNING,wraplength=920,foreground='#834719',font=('Segoe UI',10,'bold'),justify='left');self.warning.pack(fill='x',pady=(0,12))
        body=ttk.Frame(self,style='Main.TFrame');body.pack(fill='both',expand=True)
        body.columnconfigure(0,weight=1);body.columnconfigure(1,weight=2);body.rowconfigure(0,weight=1)
        left=ttk.Frame(body,padding=18,style='Card.TFrame');left.grid(row=0,column=0,sticky='nsew',padx=(0,10))
        right=ttk.Frame(body,padding=18,style='Card.TFrame');right.grid(row=0,column=1,sticky='nsew')
        ttk.Label(left,text='01 / Исходные данные',style='Card.TLabel',font=('Segoe UI',15,'bold')).pack(anchor='w')
        ttk.Label(left,text='Температура тела, °C',style='Card.TLabel').pack(anchor='w',pady=(16,4))
        self.temperature_entry=ttk.Entry(left,textvariable=self.temperature,font=('Segoe UI',14));self.temperature_entry.pack(fill='x')
        ttk.Label(left,text='Технический диапазон 30–45 °C',style='Card.TLabel',foreground=MUTED,font=('Segoe UI',9)).pack(anchor='w',pady=(4,10))
        ttk.Label(left,text='Признаки (снятый флажок = Нет)',style='Card.TLabel',font=('Segoe UI',10,'bold')).pack(anchor='w',pady=(0,5))
        self.checkbuttons={}
        for k in SYMPTOMS:
            cb=ttk.Checkbutton(left,text=LABELS[k],variable=self.flags[k],style='Card.TCheckbutton');cb.pack(anchor='w',pady=1);self.checkbuttons[k]=cb
        self.analyse_button=ttk.Button(left,text='Выполнить анализ',command=self.run_analysis,style='Action.TButton');self.analyse_button.pack(fill='x',pady=(14,5))
        self.clear_button=ttk.Button(left,text='Очистить',command=self.clear);self.clear_button.pack(fill='x')
        ttk.Button(left,text='Загрузить искусственный пример',command=self.demo).pack(fill='x',pady=(5,0))
        ttk.Label(right,text='02 / Результат анализа',style='Card.TLabel',font=('Segoe UI',15,'bold')).pack(anchor='w')
        self.status=ttk.Label(right,text='Ожидается учебный пример',style='Card.TLabel',foreground=BLUE,font=('Segoe UI',12,'bold'),wraplength=510);self.status.pack(anchor='w',pady=(12,8))
        self.error_label=ttk.Label(right,textvariable=self.error,foreground='#a12627',wraplength=510,style='Card.TLabel');self.error_label.pack(fill='x',pady=(0,5))
        frame=ttk.Frame(right,style='Card.TFrame');frame.pack(fill='both',expand=True)
        self.output=tk.Text(frame,wrap='word',font=('Segoe UI',11),bg='#f5f8fb',fg=INK,relief='flat',padx=14,pady=12,state='disabled',width=43,height=16)
        sb=ttk.Scrollbar(frame,orient='vertical',command=self.output.yview);self.output.configure(yscrollcommand=sb.set);sb.pack(side='right',fill='y');self.output.pack(side='left',fill='both',expand=True)
        ttk.Label(right,text='Результат — сумма условных весов правил, не медицинская вероятность.',style='Card.TLabel',foreground=MUTED,wraplength=510).pack(fill='x',pady=(10,0))
        ttk.Label(self,text='Локальный режим • данные не сохраняются • Python / Tkinter / RDFLib',font=('Segoe UI',9),foreground=MUTED).pack(anchor='w',pady=(10,0))
    def show(self,text):
        self.output.configure(state='normal');self.output.delete('1.0','end');self.output.insert('1.0',text);self.output.configure(state='disabled')
    def run_analysis(self):
        selected={k for k,flag in self.flags.items() if flag.get()}
        try: result=self.engine.analyse(self.temperature.get(),selected)
        except ValueError as error:
            self.error.set(str(error));self.last_result=None;self.show('');self.status.configure(text='Ошибка ввода');self.temperature_entry.focus_set();return
        self.error.set('');self.last_result=result
        self.status.configure(text='Недостаточно данных' if not result.leaders else 'Равенство баллов' if result.status=='R9' else 'Учебное совпадение правил')
        self.show(result.display())
    def clear(self):
        self.temperature.set('');[flag.set(False) for flag in self.flags.values()];self.error.set('');self.last_result=None;self.show('');self.status.configure(text='Ожидается учебный пример')
    def demo(self):
        self.clear();self.temperature.set('38,0')
        for k in ('cough','headache','weakness','muscle_pain','loss_smell'):self.flags[k].set(True)
        self.run_analysis()

def main():
    root=tk.Tk();root.title('DiagnosisAI — учебная экспертная система');root.geometry('1100x780');root.minsize(1000,720);root.configure(bg=BG)
    Application(root);root.mainloop()

if __name__=='__main__':main()
