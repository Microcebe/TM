from numpy import * # for linear algebra, working with matrices
import pandas as pd # reading data
from matplotlib import pyplot as plt # showing images
import os
from pathlib import Path

# Configurable locations (defaults are relative to the current working directory)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))

data = pd.read_csv(DATA_DIR / "mnist" / "train.csv")
# print(data.head()) # test if we have the right data

data = array(data) # transform in array to be able to do linear algebra on it
m, n = data.shape
random.shuffle(data)

data_dev = data[0:1000].T # divide data: dev to test parameters and peformance on and the rest to train on
Y_dev = data_dev[0]
X_dev = data_dev[1:n]
X_dev = X_dev / 255.

data_train = data[1000:m].T
Y_train = data_train[0] #array of the labels
X_train = data_train[1:n] #array of data with each pixel value
X_train = X_train / 255.

def init_params():
    W1=random.rand(10,784)-0.5 # creates W1 matrix populated with values between 0 and 1
    b1=random.rand(10,1)-0.5
    W2=random.rand(10,10)-0.5
    b2=random.rand(10,1)-0.5
    return W1,b1,W2,b2

def ReLu(Z):
    return maximum(0,Z) # goes through each element of Z and returns 0 if <0 and Z if >0

def softmax(Z):
    exp_Z = exp(Z - amax(Z, axis=0, keepdims=True))
    return exp_Z / sum(exp_Z, axis=0, keepdims=True)

def forward_prop(W1,b1,W2,b2,X):
    Z1 = W1.dot(X) + b1
    A1 = ReLu(Z1)
    Z2= W2.dot(A1) + b2
    A2= softmax(Z2)
    return Z1, A1, Z2, A2

def one_hot(Y):
    one_hot_Y = zeros(shape=(size(Y), max(Y)+1)) # creates array of zeros: Y.size is nb of examples m and Y.max()+1 is nb of output classes
    one_hot_Y[arange(size(Y)), Y] = 1 # for each row(np.arange(Y.size)), go to the column (Y) and set it to 1
    one_hot_Y=one_hot_Y.T
    return one_hot_Y

def deriv_ReLu(Z):
    return Z >0 #when boolean converted to number; True=1 false=0

def back_prop(Z1, A1, Z2, A2, W2, Y,X):
    m=size(Y)
    one_hot_Y = one_hot(Y)
    dZ2= A2 - one_hot_Y
    dW2= 1 / m * dZ2.dot(A1.T)
    db2= 1/m * sum(dZ2)
    dZ1 = W2.T.dot(dZ2) * deriv_ReLu(Z1)
    dW1= 1 / m * dZ1.dot(X.T)
    db1= 1/m * sum(dZ1)
    return dW1, db1, dW2, db2

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1= W1-alpha*dW1
    b1= b1-alpha*db1
    W2= W2-alpha*dW2
    b2= b2-alpha*db2
    return W1,b1,W2,b2

def get_predictions(A2):
    return argmax(A2,0) #takes index of max in array : onehot y

def get_accuracy(predictions,Y):
    print(predictions,Y)
    return sum(predictions==Y) / Y.size #sums right prediction and divides by total

def gradient_descent(X, Y, iterations, alpha):
    W1,b1,W2,b2= init_params()
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_prop(W1,b1,W2,b2,X)
        dW1, db1, dW2, db2 = back_prop(Z1, A1, Z2, A2, W2, Y,X)
        W1,b1,W2,b2= update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        if i %10 ==0:
            print("Iteration ",i)
            print("Accuracy: ",get_accuracy(get_predictions(A2),Y))
            # print("Parameters:")
            # print("W1:", W1)
            # print("b1:", b1)
            # print("W2:", W2)
            # print("b2:", b2)
    
    return W1,b1,W2,b2

#                   TRAIN
# W1,b1,W2,b2 = gradient_descent(X_train, Y_train, 1000, 1)

#                   SAVE PARAMETERS OF THE TRAINED NN
import pickle

# params = {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}
# with open(RESULTS_DIR / "mnist_numpy" / "trained_params.pkl", 'wb') as f:
#     pickle.dump(params, f)

#                   TEST ON NEW CASES
with open(RESULTS_DIR / "mnist_numpy" / "trained_params.pkl", 'rb') as f:
    loaded_params = pickle.load(f)

# Retrieve the parameters
loaded_W1 = loaded_params['W1']
loaded_b1 = loaded_params['b1']
loaded_W2 = loaded_params['W2']
loaded_b2 = loaded_params['b2']

def make_predictions(X):
    _, _, _, A2 = forward_prop(loaded_W1,loaded_b1,loaded_W2,loaded_b2, X)
    predictions = get_predictions(A2)
    return predictions

def test_prediction(index):
    current_image = X_train[:, index, None]
    print(shape(current_image))
    prediction = make_predictions(X_train[:, index, None])
    label = Y_train[index]
    print("Prediction: ", prediction)
    print("Label: ", label)
    
    current_image = current_image.reshape((28, 28)) * 255
    plt.gray()
    plt.imshow(current_image, interpolation='nearest')
    plt.show()

# test_prediction(random.randint(1,n))

from tkinter import *
import tkinter as tk
import win32gui
from PIL import ImageGrab, Image

# class DrawingPad:
#     def __init__(self, root, width=560,height=560, bg="black"):
#         self.root = root
#         self.root.title("Simple Drawing Pad")

#         self.pixel_size = 3
        

#         self.canvas = tk.Canvas(root, bg=bg, width=width, height=height)
#         self.canvas.pack(expand=tk.YES, fill=tk.BOTH)

#         self.canvas.bind("<B1-Motion>", self.paint)

#         self.create_pixel_matrix()
#         self.process_button = tk.Button(root, text="Process", command=self.make_predictions)
#         self.process_button.pack(side=tk.BOTTOM)
#         self.clear_button = tk.Button(root, text="clear", command=self.clear)
#         self.clear_button.pack(side=tk.BOTTOM)

#     def create_pixel_matrix(self):
#         self.pixel_matrix = [[0] * (self.canvas.winfo_reqwidth() // self.pixel_size) for _ in range(self.canvas.winfo_reqheight() // self.pixel_size)]

#     def paint(self, event):
#         x = event.x // self.pixel_size
#         y = event.y // self.pixel_size

#         if self.pixel_matrix[y][x] == 0:
#             x1, y1 = x * self.pixel_size, y * self.pixel_size
#             x2, y2 = x1 + self.pixel_size, y1 + self.pixel_size
#             self.canvas.create_rectangle(x1, y1, x2, y2, fill="white", outline="")
#             self.pixel_matrix[y][x] = 255
    
#     def end_application(self):
#         self.root.destroy()
    
#     def clear(self):
#         self.canvas.delete("all")
#         self.create_pixel_matrix()
    
#     def make_predictions(self):
#         X=[]
#         for x in range(self.canvas.winfo_reqwidth() // self.pixel_size):
#             for y in range(self.canvas.winfo_reqheight() // self.pixel_size):
#                 X.append([self.pixel_matrix[x][y]])
#         X = array(X)
#         print(X)
#         print(type(X))
        # resized_matrix = zeros((28, 28), dtype=float)
        # for i in range(28):
        #     for j in range(28):
        #         block = X[i * 20:(i + 1) * 20, j * 20:(j + 1) * 20]
        #         if count_nonzero(block) > 0:
        #             resized_matrix[i, j] = mean(block)
        # print("Resized Matrix:")
        # print(resized_matrix)
        # resized_matrix=resized_matrix/255.
        # _, _, _, A2 = forward_prop(loaded_W1,loaded_b1,loaded_W2,loaded_b2, X)
        # predictions = get_predictions(A2)
        # print("Prediction : ", predictions)
  

# if __name__ == "__main__":
    # root = tk.Tk()
    # drawing_pad = DrawingPad(root)
    # root.mainloop()


def predict_digit(img):
    #resize image to 28x28 pixels
    img = img.resize((1,784))
    #convert rgb to grayscale
    img = img.convert('L')
    img = array(img)
    #reshaping to support our model input and normalizing
    print(shape(img))
    print(shape(img))
    img = img/255.0
    #predicting the class
    return make_predictions(img)
    

class App(tk.Tk):
    def __init__(self):
        tk.Tk.__init__(self)
        self.x = self.y = 0
        # Creating elements
        self.canvas = tk.Canvas(self, width=300, height=300, bg = "white", cursor="cross")
        self.label = tk.Label(self, text="Thinking..", font=("Helvetica", 48))
        self.classify_btn = tk.Button(self, text = "Recognise", command =         self.classify_handwriting) 
        self.button_clear = tk.Button(self, text = "Clear", command = self.clear_all)
        # Grid structure
        self.canvas.grid(row=0, column=0, pady=2, sticky=W, )
        self.label.grid(row=0, column=1,pady=2, padx=2)
        self.classify_btn.grid(row=1, column=1, pady=2, padx=2)
        self.button_clear.grid(row=1, column=0, pady=2)
        #self.canvas.bind("<Motion>", self.start_pos)
        self.canvas.bind("<B1-Motion>", self.draw_lines)
    def clear_all(self):
        self.canvas.delete("all")
    def classify_handwriting(self):
        HWND = self.canvas.winfo_id() # get the handle of the canvas
        rect = win32gui.GetWindowRect(HWND) # get the coordinate of the canvas
        im = ImageGrab.grab(rect)
        digit = predict_digit(im)
        self.label.configure(text=digit)
    def draw_lines(self, event):
        self.x = event.x
        self.y = event.y
        r=8
        self.canvas.create_oval(self.x-r, self.y-r, self.x + r, self.y + r, fill='black')
app = App()
mainloop()