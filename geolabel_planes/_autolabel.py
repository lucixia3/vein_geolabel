import importlib.util, os, numpy as np, nibabel as nib, joblib
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE))
spec=importlib.util.spec_from_file_location("gl",os.path.join(HERE,"geolabel.py")); gl=importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
clf=joblib.load(gl.MODEL_PATH)['clf']
todo=[x.strip() for x in open(os.path.join(HERE,"_todo_ids.txt")) if x.strip()]
outdir=os.path.join(ROOT,"segments_autolabeled"); os.makedirs(outdir,exist_ok=True)
print(f"Auto-labelizando {len(todo)} casos -> {outdir}", flush=True)
for i,cid in enumerate(todo):
    fin=os.path.join(ROOT,"segments",f"{cid}.nii.gz")
    img=nib.load(fin); vin=np.asanyarray(img.dataobj)
    inset=sorted(np.unique(vin).tolist())
    out=gl.predict_volume(clf,vin,img.affine)
    hdr=img.header.copy(); hdr.set_data_dtype(np.int16)
    nib.save(nib.Nifti1Image(out,img.affine,hdr), os.path.join(outdir,f"{cid}_labeled.nii.gz"))
    print(f"[{i+1}/{len(todo)}] {cid} listo | input_clases={inset} | out_clases={sorted(np.unique(out).tolist())}", flush=True)
print("DONE", flush=True)
