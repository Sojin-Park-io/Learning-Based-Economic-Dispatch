% Author: Sojin Park, PhD Student in Electrical and Computer Engineering, UT Austin
%
% Reference economic dispatch of the IEEE 30-bus system with non-zero
% minimum generation, solved with MATPOWER/MOST. Exports the dispatch,
% marginal prices and generator-limit multipliers used to validate the
% primal-dual learning results.

clc
clear all
close all

%% Case selection
casefiles = "case_ieee30";
%casefiles = ["case_ieee30"];


% mpc = loadcase(casefiles);
% mpc.branch(:, 6) = 0; % disable line flow limits (mimic no network case)
% mpc.gencost(:,5) = 0;
% mpc.gencost(:,6) = [20, 10, 30, 40, 50, 60]';
% mpopt = mpoption('verbose', 2, 'most.solver', 'GUROBI');
% r1 = rundcopf(mpc, mpopt);
% Pg1 = r1.gen(:, 2);
% lam1 = r1.bus(:, 14);

%% Modify the case: minimum generation, linear costs, total load of 510.2 MW
mpc = loadcase(casefiles);
mpopt = mpoption('verbose', 2, 'most.solver', 'GUROBI');
mpopt = mpoption(mpopt, 'most.dc_model', 0);
mpc.gen(1:3,10)= 20;
Pminmax = mpc.gen(:,9:10);

average = mean(Pminmax,2);
cp = mpc.gencost(:,5:end);
mpc.gencost(:,5) = 0;
mpc.gencost(:,6) = [20, 10, 30, 40, 50, 60]';
Load = mpc.bus(:,3);
Load_sum = sum(Load);
mpc.bus(:,3) = Load*510.2/Load_sum;
Load = mpc.bus(:,3);

%% Solve with MOST and read the dispatch and multipliers
mdi = loadmd(mpc);
mdo = most(mdi, mpopt);
r2 = mdo.flow.mpc;
Pg2 = r2.gen(:, 2);
lam2 = r2.bus(:, 14);
mu2 = r2.gen(:,22);
ml2 = r2.gen(:,23);

Pminmax = mpc.gen(:,9:10);
cp = mpc.gencost(:,5:end);

%% Export to Excel
Input = [Load, lam2];
Output = [Pg2, Pminmax, cp, mu2, ml2];

excelFile_input = "Input_"+casefiles+"_min.xlsx";
excelFile_output = "Output_"+casefiles+"_min.xlsx";
writematrix(Input, excelFile_input, 'Sheet', casefiles);
writematrix(Output, excelFile_output, 'Sheet', casefiles);
