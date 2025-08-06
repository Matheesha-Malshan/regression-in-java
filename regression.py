import numpy as np


np.random.seed(42)
x=np.linspace(0,100,100) 
noise=np.linspace(-10,10,100)
y=2*x+3+noise

def model():
	w=np.array([-1,-1])
	data=np.c_[x,np.ones(100,)]
	y_pred=np.dot(data,w)
	
	intital_error=(1/(2*100))*np.sum((y_pred-y)**2)
	
	for i in range(50):
		gradient=(1/100)*np.dot(data.T,(np.dot(data,w)-y))
		w=w-0.01*gradient
		
	y_pred_=np.dot(data,w)	
	error=(1/(2*100))*np.sum((y_pred_-y)**2)
		
	return w,error,intital_error
	
w,error,intital_error=model()

print("initial error0",intital_error,"error",error)
