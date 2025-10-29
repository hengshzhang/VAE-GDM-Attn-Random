from get_order import *
import torch
import sys
sys.path.append('..')



def read_multiple_files(path: str, number: int, usecols="E:L", nrows=8):
    '''
    函数的作用：
        这个函数会一次读入多个.xlsx文件的指定区域的数据，将其保存为一个矩阵
    参数：
        path:读取文件所在的路径,这个文件命名必须是有规律的,比如1.xlsx,2.xlsx...
             如果，是其他命名，可以在代码中修改
        number:读取多少个文件
        usecols:要读取的列的范围
        nrows:要读取的行数
    '''
    results = []
    for i in range(1, number+1):
        # 定义文件的名字，1.xlsx - 51.xlsx
        file_path = path + str(i) + ").xls"
        #print(file_path)
        # 读取Excel文件的第四行到第11行的第E列到第L列
        data = pd.read_excel(file_path, header=None, skiprows=3, usecols="E:L", nrows=8)
        #print(data.values)
        # 创建一个张量数组来保存这个文件
        result.append(data.values)
        

    # 将51个张量保存成npy格式，方便下次使用
    my_array = np.array(result)
    # 保存到文件
    np.save("new_data.npy", my_array)
    my_array = torch.tensor(my_array)
    return my_array


def get_final_order(matrix_list):

    # 读取数据
    # matrix_list = read_multiple_files('New data4/sale (', 101, )
    # matrix_list += 1
    result = get_order(8, matrix_list.numpy(), 0, "data_set/group_csv.csv", "data_set/normalization.csv",
                        "data_set/pGi.csv", "data_set/AjGi.csv", "data_set/SAi.csv")
    write_csv("data_set/result.csv", result, 0);
    return result

# if __name__=="__main__":
#     print("result", get_final_order())