# GDM_HCVAE_Self_attention
The code for this study was developed based on Python 3.10 , and the folder where the code 
resides contains the following code files: 
1) class_D_HCVAE.py:  This file is mainly used to define the proposed model in our study, 
   and the model named as Attention Dual Conditional Hierarchical Variational Auto-Encoder.
2) HCVAE_Attn_Radom_train.py: This file is used to train the model defined in this study, 
   and the data used is located in the folder “Expert_data”, and the generated random matrices.
3) HCVAE_Attn_Generation.py, is utilized to refine the proposed model, and the data set is the
   combination of expert_data and individual_data. 
4) Self_attention_generation.py: This file is the complete large-scale group 
   decision-making process, which can be executed to obtain the final decision results, 
   as well as the corresponding data analysis results.
5) The files named like: HCVAE_Attn_N_r_g.py, correspond to the model training in the 
   simulation experiment. Where N denotes the number of generated numerical matrices, 
   r denotes the number of bases in the set of linguistic items, and g denotes the 
   number of candidates in the group decision-making.
6) The files named like, Self_attention_generation_100_5_6.py, were utilized to obtain
   the final results in the simulation experiments via CRP method with self-attention.
7) Code running: First, optional terminal runtime program; Second, the PyTorch 
   framework needs to be installed, "pip install torch", and "pip install xlrd" to read .xls files; 
   Third, running example, "HCVAE_Attn_Generation.py" and "Self_attention_generation.py".
   and the folds "res" and "res_CI" stored the other results.
8) In the project, the folder “Expert_data” and "Individual_data" contains the expert and individual 
   data used for the project and “Discrete HCVAE_model_save” contains the trained model. All files 
   included in the project can be run under PyCharm 2022.1.3 (Community Edition) no modification or 
   configuration required,  and the brief descriptions of the functions are included in the code files.  
9) The code utilized to comparing with other methods are located in folder "Comparison code",
    and the obtained comparison results are stored in fold "comparison_result", the sub folder "./consist 
    comparison" contained the code for consistency index comparison, and "./consensus comparison" 
    contained the code for CRP comparison, and the comparing results were saved in
    the sub folder, "./comparison_result".
      

