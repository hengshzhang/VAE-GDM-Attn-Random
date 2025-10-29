import numpy as np
import pandas as pd
import math
import csv
import os

#分组
def get_group(group, all_list_normalization):
    # 将列表中的数据进行分组 
    # step 1：找到所有列表中的最大的值，按照最大值所在的位置进行分组
    for i in range(len(all_list_normalization)):
        #print(i)
        list_group = []
        max_value = max(all_list_normalization[i])
        for j in range(len(all_list_normalization[i])):
            if max_value == all_list_normalization[i][j]:
                list_group.append(j)
        for j in range(len(list_group)):
            group[list_group[j]].append(all_list_normalization[i])

#计算行除列的值
def get_probility(matrix_average_group,data_degree):
    [long, wide] = np.shape(matrix_average_group)
    probility_Ai = []
    list_probility_Ai_index = []
    for i in range(data_degree):
        probility_Ai.append(-1)
        list_probility_Ai_index.append(i)
    list_group_novalue_index = []
    #先将行为0的下标记录在list_avetemp中
    for i in range(wide):
        sum_rows = 0.0
        for j in range(wide):
            sum_rows += matrix_average_group[i][j]
        if sum_rows==0:
            list_group_novalue_index.append(i)
    #将list_avetemp中的值拿出来，将其对应的下标中的值的最终结果置为0
    for i in range(len(list_group_novalue_index)):
        probility_Ai_index = list_group_novalue_index[i]
        probility_Ai[probility_Ai_index] = 0.0
    #然后删除其中分组没有数据的那一行一列
    list_group_novalue_index.reverse()
    for i in range(len(list_group_novalue_index)):
        matrix_average_group = np.delete(matrix_average_group, list_group_novalue_index[i], axis=1)  # 删除行
        matrix_average_group = np.delete(matrix_average_group, list_group_novalue_index[i], axis=0)  # 删除列
        #删除概率为零对应的下标
        list_probility_Ai_index.remove(list_group_novalue_index[i])
    [long, wide] = np.shape(matrix_average_group)
    for i in range(wide):
        sum = 0.0
        for j in range (wide):
            sum += matrix_average_group[i][j] / matrix_average_group[j][i]
        #找出对应的真实下标
        real_index = list_probility_Ai_index[i]
        probility_Ai[real_index] = sum
    return probility_Ai

# 这里应该是对挑选出来的初始化数值矩阵进行归一化。后面的get_optimal_matrix函数中会用到。
def normalization(matrix):
    norm_multiply = []      # 求8个乘积
    norm_geometric_mean = []      # 求几何平均值
    normlization_result = []         # 归一化
    [long,wide] = np.shape(matrix)      # 几何平均值
    #将每行数据取出，计算其乘积
    for i in range(long):
        muls = np.prod(matrix[i])
        norm_multiply.append(muls)
    #将每行数据的乘积开n次方
    for i in range(len(norm_multiply)):
        norm_geometric_mean.append(math.pow(norm_multiply[i], 1 / len(norm_multiply)))
    sum_norm_geometric_mean = sum(norm_geometric_mean)
    #归一化处理
    for i in range(len(norm_geometric_mean)):
        normlization_result.append(norm_geometric_mean[i] / sum_norm_geometric_mean)
    return normlization_result

def write_csv(path,datas,flag):
    """
    @beief 将矩阵或列表写入csv文件
    @param[in] flag 传入1表示写入的是矩阵，传入0表示写入的是行
    """
    file_csv = open(path, 'a+',newline='')
    writer = csv.writer(file_csv)
    if flag == 1:         #flag为1时，写入的是矩阵
        for data in datas:
            writer.writerow(data)
        file_csv.close()
    else:
        writer.writerow(datas)
        file_csv.close()
    


'''
def get_order(data_degree, rounding, all_list_normalization, group_csv, probility_csv, list_original_index, list_real_index):
    # 根据归一化结果分组
    # step 1: 定义一个字典， 将其归一化列表中的值分到字典中
    group = {}
    for i in range(data_degree - rounding):
        group.setdefault(i, [])

    get_group(group, all_list_normalization)

    # 将分组结果写入文件中
    write_csv(group_csv, [str(rounding + 1) + "time"], 0)
    for i in range(data_degree - rounding):
        if i in group.keys():
            write_csv(group_csv, ["group" + str(i + 1)], 0)
            write_csv(group_csv, group[i], 1)
        else:
            write_csv(group_csv, ["group" + str(i + 1)], 0)
            write_csv(group_csv, [[]], 1)

    # 求每组比率 ，即p(Gi)
    group_rate = []
    total_rate = 0
    print(len(group))
    for i in range(len(group)):
        total_rate = total_rate + len(group[i])
    for i in range(data_degree - rounding):
        if i in group.keys():
            group_rate.append(len(group[i]) / total_rate)
        else:
            group_rate.append(0)

    # 对组内数据进行聚合,计算p(Aj|Gi)
    probolity_matrix = np.zeros((data_degree - rounding, data_degree - rounding))
    # 按列进行平均
    for i in range(data_degree - rounding):
        if len(group[i]) == 1:
            probolity_matrix[i] = group[i][0]
        elif len(group[i]) > 1:
            probolity_matrix[i] = np.array(group[i]).mean(axis=0)
        else:
            continue

    write_csv(probility_csv, [str(rounding + 1) + "time"], 0)
    write_csv(probility_csv, probolity_matrix, 1)
    write_csv(probility_csv, [[]], 1)
    write_csv(probility_csv, ["group_rate:"], 0)
    write_csv(probility_csv, group_rate, 0)

    probility_result = get_probility(probolity_matrix, data_degree - rounding)

    # 计算S(Ai)
    for i in range(len(probility_result)):
        probility_result[i] = probility_result[i] * group_rate[i]

    # problity_value 保存当前rounding的概率最大值
    probility_value = []
    probility_max_index = probility_result.index(max(probility_result))  # 得到概率值最大的下标
    probility_value.append(max(probility_result))  # 保存最大概率值
    return probility_value, probility_max_index
    #confuse_index = list_original_index[probility_max_index]  # 得到真正的下标
    #list_real_index.append(confuse_index)  # 保存真正的下标
    #list_original_index.remove(confuse_index)
    #return list_original_index, list_real_index
'''


def groupInfo_write_csv(group_csv, rounding, data_degree, group, GroupNumber = 0):
    """
    @brief 将分组结果写入到csv文件中
    @param group 分组变量
    @param rounding 第rounding轮分组
    @param data_degree 矩阵阶数
    @param group_csv 要写入的文件路径名称
    @param setnumber 表示当前小组的分组信息, 这个小组就是第一部分的分组，生成的新的矩阵对应分组
           默认值为0
    """
    # 如果传入参数为空，表示，不写入内容，直接退出当前函数
    if (group_csv == ""):
        return
    # 将分组结果写入文件中, 组编号从1开始
    if GroupNumber != 0:
        write_csv(group_csv, [str(GroupNumber) + "set"], 0)
    for i in range(data_degree - rounding):
        if i in group.keys():
            write_csv(group_csv, ["group" + str(i + 1)], 0)
            write_csv(group_csv, group[i], 1)
        else:
            write_csv(group_csv, ["group" + str(i + 1)], 0)
            write_csv(group_csv, [[]], 1)

def get_pGi(group, data_degree:int, rounding:int):
    """
    @brief 计算每组的比率p(Gi) 
    @param group
    @param data_degree 表示决策矩阵的阶数
    @param rounding 表示现在进行到了第几轮（正在选择排名第rounding重要的方案)
    @return group_rate
    """
    # 求每组比率 ，即p(Gi)
    group_rate = []
    total_rate = 0
    #print(len(group))
    for i in range(len(group)):
        total_rate = total_rate + len(group[i])
    for i in range(data_degree - rounding):
        if i in group.keys():
            group_rate.append(len(group[i]) / total_rate)
        else:
            group_rate.append(0)
    return group_rate

# 对组内数据进行聚合,计算p(Aj|Gi)
def get_pAjGi(data_degree, rounding, group):
    probolity_matrix = np.zeros((data_degree - rounding, data_degree - rounding))
    # 按列进行平均
    for i in range(data_degree - rounding):
        if len(group[i]) == 1:
            probolity_matrix[i] = group[i][0]
        elif len(group[i]) > 1:
            probolity_matrix[i] = np.array(group[i]).mean(axis=0)
        else:
            continue
    return probolity_matrix

def get_SAi(probolity_matrix, data_degree, rounding, group_rate):
    """
    @brief 根据公式，计算S(Ai)的值，将当前rounding的所有候选方案的S(Ai)值保存为列表返回
    @return probility_result 当前rounding的S(Ai)结果列表
    """
    # 计算S(Ai)
    # 计算行除以列的值
    probility_result = get_probility(probolity_matrix, data_degree - rounding)
    #print(len(probility_result))
    # 将p(Gi) 和行除以列的值带入，计算S(A1) - S(A6)
    for i in range(len(probility_result)):
        probility_result[i] = probility_result[i] * group_rate[i]
    return probility_result


def get_best_opt(probility_result, deleted_indices_set, order_result):
    """
    @brief 找出当前轮的最优候选方案的下标, 并保存在最终的结果列表中
    @param probility_result 当前rounding S(Ai)计算出来的值的大小
    @param delete_indices 已经删除备选方案的集合
    @param order_result 最终备选方案的排序
    @return probility_max_index 返回当前轮选中的备选方案下表
    @return delete_index 返回这个备选方案在当前rounding中的下表，即为后面要删除的行和列下表
    @return probility_value 当前轮最大值的大小
    """
    # problity_value 保存当前rounding的概率最大值
    # 这个最大值就是当前轮选出来的最优结果
    probility_value = max(probility_result)  # 保存最大概率值
    # 得到概率值最大的下标
    probility_max_index = probility_result.index(max(probility_result))  

    #print(f'probility_max_index{probility_max_index}')
    # 这个下标是删除了列以后的相对下表，要得到其原始位置的下表
    original_index = probility_max_index
    for delete_index in deleted_indices_set:
        # 如果现在选出来的index在已经删除index的后面，那就说明，当前选出来的index
        # 其原始位置应该更靠后，反之，如果当前选出来的index前面还没有列被删除，那么当前index就是原始数组中的位置
        if probility_max_index >= delete_index:
            probility_max_index += 1

    # 将已经删除的列索引加入集合set
    deleted_indices_set.add(probility_max_index)
    #print(delete_indices)

    #print(probility_max_index) 
    # 将当前选出来的因素加入到序列里面
    order_result.append(probility_max_index+1)
    return probility_max_index, original_index, probility_value

# 删除生成决策矩阵中的已经挑选出来的方案Ai
def delete_best_opt(original_index, group_gen_matrix_list):
    """
    @brief 删除当前选中的最优方案在矩阵中对应的行和列，方便下一轮搜索
    @param original_index 要删除的因素对应的下表，从0开始
    @param group_gen_matrix_list 要修改的矩阵
    @return next_rounding_matrix_list 下一轮要使用的矩阵列表
    """
    new_group_gen_matrix_list = []
    # 删除生成决策矩阵中的已经挑选出来的方案Ai
    for matrix in group_gen_matrix_list:
        # 删除矩阵的的第i行
        print(matrix)
        print("original_index", original_index)
        # 如果matrix是numpy的array
        if isinstance(matrix, np.ndarray):
            # 删除对应的行和列
            new_matrix = np.delete(matrix, original_index, axis=0)
            new_matrix = np.delete(new_matrix, original_index, axis=1)
            new_group_gen_matrix_list.append(new_matrix)
            print(new_matrix)
        else:
        # 如果删除的matrix是list用下面的代码
            del matrix[original_index]
            for row in matrix:
                #删除矩阵的指定列
                del row[original_index]
            new_group_gen_matrix_list.append(matrix)
            print(matrix)

    # 删除每个cluster中的每个matrix已经为空的行
    # 即如果所有元素都被清除，那就将matrix转换为[]
    for matrix in new_group_gen_matrix_list:
        if isinstance(matrix, list):
            matrix = [row for row in matrix if row]
        else:
            # 如果为array,当一个二维array行列被删除完以后，会自动变成[]
            break

    # 删除group_gen_matrix_list中为[]的cluster
    if isinstance(new_group_gen_matrix_list[0], np.ndarray):
        new_group_gen_matrix_list = [matrix for matrix in new_group_gen_matrix_list if matrix.size > 0]
    else:
        new_group_gen_matrix_list = [matrix for matrix in new_group_gen_matrix_list if matrix]

    group_gen_matrix_list = new_group_gen_matrix_list # 修修改group_gen_matrix_list
    return new_group_gen_matrix_list

def get_one_time_order(data_degree:int, group_gen_matrix_list:list, rounding:int, group_csv:str, setnumber:int, normalization_csv_path:str, pGi_csv_path:str, AjGi_csv_path:str, SAi_csv_path:str):
    """
    @brief 获得一组的S(Ai)排序, 不进行递归迭代，一次计算出一组的所有排序
    @param[in]  data_degree 决策矩阵的阶数
    @param[in]  group_gen_matrix_list 要处理的决策矩阵列表
    @param[in]  rounding 表示现在找最优方案到了第几轮
    @param[in]  group_csv 当前轮分组信息要保存的到的csv文件
    @param[in]  setnumber 当前操作的分组下标
    @param[in]  normalization_path 将每一组的normalization化后的数据写入文件
    
    @return probility_result 当前轮S(Ai)得到的列表
    """
    # 遍历所有簇的所有矩阵，并进行归一化处理
    all_normalization_list = []
    write_csv(normalization_csv_path, ["set" + str(setnumber+1)], 0)
    for matrix in group_gen_matrix_list:
        nor_matrix = normalization(matrix)
        # 将每组归一化的结果保存起来
        all_normalization_list.append(nor_matrix)
        #print(all_list_normalization)
    #将当前set归一化后的结果写入到文件中, 归一化后的是一个矩阵
    write_csv(normalization_csv_path, all_normalization_list, 1)

    # 根据归一化结果分组
    # step 1: 定义一个字典， 将其归一化列表中的值分到字典中
    group = {}
    for i in range(data_degree - rounding):
        group.setdefault(i, [])
    get_group(group, all_normalization_list)
    #print(group)

    # 将分组结果写入文件中
    groupInfo_write_csv(group_csv, rounding, data_degree, group, setnumber)
    #print("get_group_end")

    # 求每组比率 ，即p(Gi)
    group_rate = get_pGi(group, data_degree, rounding)
    write_csv(pGi_csv_path, ["set" + str(setnumber+1)], 0)
    write_csv(pGi_csv_path,group_rate,0)

    # 对组内数据进行聚合,计算p(Aj|Gi)
    probolity_matrix = get_pAjGi(data_degree, rounding, group)
    write_csv(AjGi_csv_path, ["set" + str(setnumber+1)], 0)
    write_csv(AjGi_csv_path, probolity_matrix,1)
    """
    write_csv(probility_csv, [str(rounding + 1) + "time"], 0)
    write_csv(probility_csv, probolity_matrix, 1)
    write_csv(probility_csv, [[]], 1)
    write_csv(probility_csv, ["group_rate:"], 0)
    write_csv(probility_csv, group_rate, 0)
    """

    # 计算S(Ai), 返回当前轮的S(A1) - S(A6) 的列表
    probility_result = get_SAi(probolity_matrix, data_degree, rounding, group_rate)
    write_csv(SAi_csv_path, ["set" + str(setnumber+1)], 0)
    write_csv(SAi_csv_path, probility_result,0)

    return probility_result



def get_order(data_degree, group_gen_matrix_list, setnumber, group_csv, normalization_csv_path, pGi_csv_path, AjGi_csv_path, SAi_csv_path):
    # 定义数组，保存生成决策矩阵归一化后的结果
    probility_result_list = []

    # 选取前9个元素作为例子
    #print(len(all_normalization_list))
    order_result = [] # 最后的备选方案排序
    deleted_indices_set = set() # 用集合记录已经删除的索引列
    probility_value = [] # 因素的可能性大小

    # 迭代的轮数从0开始, 每迭代一轮rounding+1
    rounding = 0

    # 遍历所有簇的所有矩阵，并进行归一化处理, 计算第一轮的normalization_list
    # 后面每一轮的group_gen_matrix
    all_normalization_list = []
    for matrix in group_gen_matrix_list:
        nor_matrix = normalization(matrix)
        all_normalization_list.append(nor_matrix)
        #print(all_list_normalization)

    while len(group_gen_matrix_list) >0 :
        # 将每一轮的归一化矩阵保存下来
        write_csv(normalization_csv_path, ["Set" + str(setnumber+1)], 0)
        write_csv(normalization_csv_path, ["Rounding" + str(rounding+1)], 0)
        write_csv(normalization_csv_path, all_normalization_list, 1)
        # 根据归一化结果分组
        # step 1: 定义一个字典， 将其归一化列表中的值分到字典中
        group = {}
        for i in range(data_degree - rounding):
            group.setdefault(i, [])
        get_group(group, all_normalization_list)
        #print(group)

        write_csv(group_csv, ["Set" + str(setnumber+1)], 0)
        # 将分组结果写入文件中, 分组从1开始
        groupInfo_write_csv(group_csv, rounding, data_degree, group, GroupNumber=0)

        # 求每组比率 ，即p(Gi)
        group_rate = get_pGi(group, data_degree, rounding)
        write_csv(pGi_csv_path, ["Set" + str(setnumber+1)], 0)
        write_csv(pGi_csv_path, ["Rounding" + str(rounding+1)], 0)
        write_csv(pGi_csv_path,group_rate,0)

        # 对组内数据进行聚合,计算p(Aj|Gi)
        probolity_matrix = get_pAjGi(data_degree, rounding, group)

        write_csv(AjGi_csv_path, ["Set" + str(setnumber+1)], 0)
        write_csv(AjGi_csv_path, ["Ronunding" + str(rounding+1)], 0)
        write_csv(AjGi_csv_path, probolity_matrix,1)

        # 计算S(Ai)
        probility_result = get_SAi(probolity_matrix, data_degree, rounding, group_rate)
        write_csv(SAi_csv_path, ["Set" + str(setnumber+1)], 0)
        write_csv(SAi_csv_path, ["Rounding" + str(rounding+1)], 0)
        write_csv(SAi_csv_path, probility_result,0)
        probility_result_list.append(probility_result)
        # 获取当前轮最优方案的下表和原始下表
        probility_max_index, original_index, probility_value_this_rounding = get_best_opt(probility_result, deleted_indices_set, order_result) 
        probility_value.append(probility_value_this_rounding)


        # 删除生成决策矩阵中的已经挑选出来的方案Ai,并获取下一轮计算所用到的矩阵列表
        group_gen_matrix_list = delete_best_opt(original_index, group_gen_matrix_list)
        
        # 根据被调整过的group_gen_matrix_list计算新一轮的
        all_normalization_list = []
        for matrix in group_gen_matrix_list:
            nor_matrix = normalization(matrix)
            all_normalization_list.append(nor_matrix)

        # 更新roundding的值，每次+1
        rounding += 1

    return probility_value, order_result, probility_result_list 

def borda_count(sequences):
    """
    @brief borda_count算法，输入为多组投票结果，输入为综合的投票结果
    @param sequences 包含多组投票结果的List
    """
    # 初始化每个元素的分数
    scores = {}
    num_elements = len(sequences[0])
    
    for seq in sequences:
        for index, element in enumerate(seq):
            if element not in scores:
                scores[element] = 0
            scores[element] += (num_elements - 1 - index)
    
    # 根据分数进行排序
    sorted_elements = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    
    # 提取排序后的元素顺序
    final_sequence = [element for element, score in sorted_elements]
    
    return final_sequence


if __name__ == '__main__':
    matrix = [
        [1.0000, 0.6822, 0.6352, 0.7219, 1.2502, 1.7368],
        [1.4657, 1.0000, 0.9004, 1.0843, 1.9910, 2.4991],
        [1.5740, 1.1105, 1.0000, 1.1663, 1.9870, 2.6636],
        [1.3908, 0.9221, 0.8573, 1.0000, 1.7169, 2.3439],
        [0.7998, 0.5022, 0.5032, 0.5824, 1.0000, 1.5287],
        [0.5757, 0.4001, 0.3754, 0.4266, 0.6541, 1.0000]
    ]
    result = normalization(matrix)
    print(result)