import numpy as np
import matplotlib.pyplot as plt

def calculate_model_output(w,b,x):
    m=x.shape
    f_wb=np.zeros(m)
    for i in range(len(x)):
        f_wb[i]=w*x[i]+b
    return f_wb

#define data
x_train=np.array([1.0,2.0])
y_train=np.array([300,500])
m=len(x_train)

#draw picture
plt.scatter(x_train,y_train,marker='x',c='r')
plt.title("House Prices")
plt.ylabel('Price (in 1000s of dollars)')
plt.xlabel('Size (1000 sqft)')
plt.show()

#Fun w,b(x)=wx+b
w=200
b=100

tmp_f_wb=calculate_model_output(w,b,x_train)
plt.plot(x_train,tmp_f_wb,c='b',label='Our Prediction')
plt.scatter(x_train,y_train,marker='x',c='r',label='Actual Values')
plt.title("Housing Prices")
plt.ylabel('Price (in 1000s of dollars)')
plt.xlabel('Size (1000 sqft)')
plt.legend()
plt.show()