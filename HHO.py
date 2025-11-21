import numpy as np
import matplotlib.pyplot as plt
import time

"""
哈里斯鹰优化算法 (Harris Hawks Optimization, HHO)

该算法模拟了哈里斯鹰的捕食行为，包括探索、包围和攻击阶段。

参考文献：
Heidari, A. A., Mirjalili, S., Faris, H., Aljarah, I., Mafarja, M., & Chen, H. (2019).
Harris hawks optimization: Algorithm and applications. Future Generation Computer Systems, 97, 849-872.
"""

class HHO:
    def __init__(self, obj_func, lb, ub, dim, pop_size=50, max_iter=1000):
        """
        初始化哈里斯鹰优化算法
        
        参数:
        ----------
        obj_func : function
            目标函数，需要最小化的函数
        lb : float or array-like
            搜索空间的下界
        ub : float or array-like
            搜索空间的上界
        dim : int
            搜索空间的维度
        pop_size : int, optional
            种群大小，默认为50
        max_iter : int, optional
            最大迭代次数，默认为1000
        """
        self.obj_func = obj_func
        self.lb = np.array(lb) if hasattr(lb, '__iter__') else np.ones(dim) * lb
        self.ub = np.array(ub) if hasattr(ub, '__iter__') else np.ones(dim) * ub
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        
        # 确保上下界维度正确
        if len(self.lb) == 1:
            self.lb = np.ones(dim) * self.lb[0]
        if len(self.ub) == 1:
            self.ub = np.ones(dim) * self.ub[0]
        
        # 初始化种群和位置
        self.population = np.zeros((self.pop_size, self.dim))
        self.fitness = np.zeros(self.pop_size)
        
        # 最佳解
        self.best_pos = None
        self.best_score = float('inf')
        
        # 收敛历史记录
        self.convergence_curve = np.zeros(self.max_iter)
        
    def init_population(self):
        """初始化种群和位置"""
        for i in range(self.pop_size):
            # 随机初始化位置
            self.population[i] = np.random.uniform(self.lb, self.ub, self.dim)
            # 计算适应度
            self.fitness[i] = self.obj_func(self.population[i])
            # 更新最佳解
            if self.fitness[i] < self.best_score:
                self.best_score = self.fitness[i]
                self.best_pos = self.population[i].copy()
    
    def update_population(self, t):
        """
        更新种群位置
        
        参数:
        ----------
        t : int
            当前迭代次数
        """
        # 计算衰减因子，从2线性减少到0
        E1 = 2 * (1 - t / self.max_iter)
        
        # 对于每个个体
        for i in range(self.pop_size):
            # 随机跳跃能量
            E0 = 2 * np.random.rand() - 1
            # 最终跳跃能量
            E = 2 * E0 * E1
            
            # 探索与开发的转换参数
            J = 2 * (1 - np.random.rand())
            
            # 选择机制
            q = np.random.rand()
            if q >= 0.5:
                # 软包围 (soft besiege)
                if abs(E) >= 1:
                    # 探索阶段
                    # 随机选择一个个体或使用全局最佳
                    if np.random.rand() < 0.5:
                        # 从种群中随机选择一个个体
                        random_index = np.random.randint(0, self.pop_size)
                        X_rand = self.population[random_index]
                        self.population[i] = X_rand - np.random.rand() * abs(X_rand - 2 * np.random.rand() * self.population[i])
                    else:
                        # 使用全局平均位置
                        X_m = np.mean(self.population, axis=0)
                        self.population[i] = (self.best_pos - X_m) - np.random.rand() * (self.lb + np.random.rand() * (self.ub - self.lb))
                else:
                    # 开发阶段 - 软包围
                    # 阶段1: 渐进式快速俯冲
                    if 0.5 > q >= 0:
                        self.population[i] = self.best_pos - E * abs(J * self.best_pos - self.population[i])
                    # 阶段2: 突然快速俯冲
                    elif 0.75 > q >= 0.5:
                        # 随机跳跃能量
                        E0 = 2 * np.random.rand() - 1
                        E = 2 * E0
                        self.population[i] = (self.best_pos - self.population[i]) - E * abs(self.best_pos - self.population[i])
                    # 阶段3: 软渐进式快速俯冲
                    else:
                        # 随机跳跃能量
                        E0 = 2 * np.random.rand() - 1
                        E = 2 * E0
                        # 从种群中随机选择一个个体
                        random_index = np.random.randint(0, self.pop_size)
                        X_rand = self.population[random_index]
                        self.population[i] = (X_rand - E * abs(X_rand - self.population[i]))
            else:
                # 硬包围 (hard besiege)
                # 随机跳跃能量
                r = np.random.rand()
                if 0.5 > r >= 0:
                    # 阶段1: 渐进式快速俯冲
                    self.population[i] = self.best_pos - E * abs(J * self.best_pos - self.population[i])
                else:
                    # 阶段2: 突然快速俯冲，带随机灌木障碍
                    # 从种群中随机选择一个个体
                    random_index = np.random.randint(0, self.pop_size)
                    X_rand = self.population[random_index]
                    # 随机灌木障碍跳跃
                    rb = np.random.normal(0, 1, self.dim)
                    self.population[i] = X_rand - E * abs(X_rand - self.population[i]) + rb
            
            # 边界处理
            self.population[i] = np.clip(self.population[i], self.lb, self.ub)
            
            # 更新适应度
            self.fitness[i] = self.obj_func(self.population[i])
            
            # 更新全局最佳
            if self.fitness[i] < self.best_score:
                self.best_score = self.fitness[i]
                self.best_pos = self.population[i].copy()
    
    def run(self):
        """
        运行哈里斯鹰优化算法
        
        返回:
        ----------
        tuple
            (最佳位置, 最佳适应度值, 收敛曲线)
        """
        # 初始化种群
        self.init_population()
        
        # 迭代优化
        for t in range(self.max_iter):
            # 更新种群
            self.update_population(t)
            
            # 记录收敛历史
            self.convergence_curve[t] = self.best_score
            
            # 打印迭代信息（每100次迭代）
            if (t + 1) % 100 == 0 or t == 0:
                print(f"迭代 {t+1}/{self.max_iter}, 最佳适应度: {self.best_score:.6f}")
        
        return self.best_pos, self.best_score, self.convergence_curve

# 测试函数定义
def sphere(x):
    """Sphere函数，全局最小值在原点，值为0"""
    return np.sum(x**2)

def rastrigin(x):
    """Rastrigin函数，全局最小值在原点，值为0"""
    A = 10
    n = len(x)
    return A * n + np.sum(x**2 - A * np.cos(2 * np.pi * x))

def rosenbrock(x):
    """Rosenbrock函数，全局最小值在(1,1,...,1)，值为0"""
    return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (x[:-1] - 1)**2)

def ackley(x):
    """Ackley函数，全局最小值在原点，值为0"""
    n = len(x)
    term1 = -20 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n))
    term2 = -np.exp(np.sum(np.cos(2 * np.pi * x)) / n)
    return term1 + term2 + 20 + np.exp(1)

# 演示代码
if __name__ == "__main__":
    # 设置随机种子，保证结果可复现
    np.random.seed(42)
    
    # 选择测试函数
    test_functions = {
        'Sphere': {
            'function': sphere,
            'lb': -100,
            'ub': 100,
            'dim': 30
        },
        'Rastrigin': {
            'function': rastrigin,
            'lb': -5.12,
            'ub': 5.12,
            'dim': 30
        },
        'Rosenbrock': {
            'function': rosenbrock,
            'lb': -30,
            'ub': 30,
            'dim': 30
        },
        'Ackley': {
            'function': ackley,
            'lb': -32.768,
            'ub': 32.768,
            'dim': 30
        }
    }
    
    # 选择要测试的函数
    func_name = 'Sphere'  # 可以改为 'Rastrigin', 'Rosenbrock' 或 'Ackley'
    func_info = test_functions[func_name]
    
    print(f"测试函数: {func_name}")
    print(f"维度: {func_info['dim']}")
    
    # 创建HHO优化器实例
    hho = HHO(
        obj_func=func_info['function'],
        lb=func_info['lb'],
        ub=func_info['ub'],
        dim=func_info['dim'],
        pop_size=50,
        max_iter=1000
    )
    
    # 记录开始时间
    start_time = time.time()
    
    # 运行优化
    best_pos, best_score, convergence_curve = hho.run()
    
    # 记录结束时间
    end_time = time.time()
    
    print(f"\n优化完成!")
    print(f"最佳适应度: {best_score:.6f}")
    print(f"最佳位置: {best_pos[:5]}..." if len(best_pos) > 5 else f"最佳位置: {best_pos}")
    print(f"运行时间: {end_time - start_time:.4f} 秒")
    
    # 绘制收敛曲线（如果matplotlib可用）
    try:
        plt.figure(figsize=(10, 6))
        plt.semilogy(convergence_curve)
        plt.title(f'HHO - {func_name} 收敛曲线')
        plt.xlabel('迭代次数')
        plt.ylabel('适应度值 (log scale)')
        plt.grid(True)
        plt.show()
    except Exception as e:
        print(f"无法绘制图形: {e}")