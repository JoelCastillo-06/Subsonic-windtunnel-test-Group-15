import numpy as np

M_air = 28.97e-3 #kg/mol
V = 21.3

p_atm = 1023.37e2
R = 8.31446
T = 23.8+273.15
T0 = 273.15
S = 110.4

c = 160e-3

mu_0 = 1.716e-5

rho = (M_air * p_atm)/(R*T)
print(f'{rho} kg/m^3')

mu = mu_0 * (T/T0)**(3/2) * (T0+S)/(T+S)
Re = (rho*V*c)/(mu)

print(f'mu is {mu}, and Re = {Re}')
deltaP = 9
qinf = 0.211804 + 1.928442 *deltaP + 1.879374e-4*deltaP**2





