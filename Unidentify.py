import tkinter as tk
from tkinter import filedialog, messagebox
from ExpungeFaces import expungeFaces
from AdversarialPerturbation import adversarialPerturbation
from DeepfakeAnonymization import deepfakeAnonymization

def select_file():
    file_path = filedialog.askopenfilename(filetypes=[('Video', ['*.mp4','*.avi','*.mov','*.mkv','*gif'])])
    if file_path:
        file_entry.delete(0, tk.END)
        file_entry.insert(0, file_path)

def execute_action():
    input_path = file_entry.get()
    if not input_path:
        messagebox.showwarning("Input Required", "Please select a valid file")
        return
    
    path_components = input_path.split(".")
    path_components[-2] += "_anonym"
    output_path = ".".join(path_components)
    
    choice = active_option.get()
    if choice == "O1":
        expungeFaces(input_path, output_path)
    elif choice == "O2":
        adversarialPerturbation(input_path, output_path)
    elif choice == "O3":
        deepfakeAnonymization(input_path, output_path)

    root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Unidentify")
    root.geometry("600x300")

    title_label = tk.Label(root, text="Unidentify", font=("Helvetica", 16, "bold"), pady=10)
    title_label.pack()

    file_frame = tk.Frame(root)
    file_frame.pack(pady=10, fill='x', padx=20)

    file_entry = tk.Entry(file_frame)
    file_entry.pack(side=tk.LEFT, expand=True, fill='x', padx=(0, 5))

    browse_btn = tk.Button(file_frame, text="Browse...", command=select_file)
    browse_btn.pack(side=tk.RIGHT)

    tk.Label(root, text="Select an operation:", font=("Helvetica", 10, "italic")).pack(anchor="w", padx=20)

    options = [
        ("Expunge faces", "O1"), 
        ("Adverserial Perturbation", "O2"), 
        ("Deepfake anonymization", "O3")
    ]
    active_option = tk.StringVar(value="O1")

    for text, value in options:
        rb = tk.Radiobutton(root, text=text, variable=active_option, value=value)
        rb.pack(anchor="w", padx=40)

    exec_btn = tk.Button(root, text="Process", bg="#4CAF50", fg="white", font=("Helvetica", 10, "bold"), command=execute_action, pady=10)
    exec_btn.pack(pady=30, ipadx=20)

    root.mainloop()