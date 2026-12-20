"""Printable prediction report with Matplotlib."""
from io import BytesIO
from textwrap import fill
from matplotlib.figure import Figure

def prediction_pdf(row):
    figure = Figure(figsize=(8.27, 11.69), facecolor="white")
    figure.text(.08,.94,"CORROSION AI",fontsize=25,color="#103d59",weight="bold")
    figure.text(.08,.905,"Corrosion rate prediction report",fontsize=14,color="#41677a")
    figure.text(.08,.83,f"{row['Predicted mm/year']:.4f} mm/year",fontsize=30,color="#1689cf",weight="bold")
    figure.text(.08,.79,f"{row['Model']}  |  {row['Relative tier']} relative tier",fontsize=12)
    details = [(key,value) for key,value in row.items() if key not in ("Predicted mm/year","Model","Relative tier")]
    body = "\n".join(fill(f"{key.replace('_',' ')}: {value}", 75) for key,value in details)
    figure.text(.08,.73,body,va="top",fontsize=10,linespacing=1.6)
    figure.text(.08,.08,fill("Relative tiers are calculated from training-target terciles. "
        "Synthetic models are for demonstration. Validate against measured data before engineering use.",90),fontsize=9,color="#41677a")
    buffer = BytesIO()
    figure.savefig(buffer,format="pdf")
    return buffer.getvalue()
