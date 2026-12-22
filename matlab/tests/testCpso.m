function tests = testCpso
tests = functiontests(localfunctions);
end

function setupOnce(tc)
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
tc.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'matlab')));
tc.TestData.data = fullfile(root,'tests','reference');
end

function testStep(tc)
rows = readmatrix(fullfile(tc.TestData.data,'steps.csv'));
tc.verifySize(rows,[12 10]);
for j = 1:size(rows,1)
    r = rows(j,:);
    [x,v] = cpso.internal.advance(r(1),r(2),r(3),r(4),r(5),r(6),1,1,r(7),r(8));
    checkClose(tc,[x v],r(9:10));
end
end

function testTrajectory(tc)
rows = readmatrix(fullfile(tc.TestData.data,'trajectory.csv'));
tc.verifySize(rows,[35 7]);
seen = zeros(35,2);
count = 0;
opts = struct('particles',5,'max_iters',6,'seed',42);
initialState = rng;
r = cpso.minimize(@loss,[-3 1],[4 7],opts);
tc.verifyEqual(rng,initialState);
tc.verifyEqual([count r.nfev r.nit],[35 35 6]);
checkClose(tc,seen,rows(:,3:4));
checkClose(tc,r.history,rows(1:5:end,7));
checkClose(tc,[r.x r.fun],rows(end,5:7));
    function f = loss(x)
        count = count+1;
        seen(count,:) = x;
        f = sum((x-[1.25 4.5]).^2);
    end
end

function testRastrigin(tc)
fn = @(X) sum((X-pi).^2 + 500*(1-cos(2*(2/25)*pi*(X-pi))), 2);
opts = struct('vectorized',true,'max_iters',50);
r = cpso.minimize(fn,[-100 -100],[100 100],opts);
tc.verifyLessThan(max(abs(r.x-pi)),1e-6);
tc.verifyEqual(r.nfev,5100);
tc.verifyTrue(all(diff(r.history)<=0));
tc.verifyEqual(r.history(end),r.fun);
end

function testScalarBatch(tc)
fn = @(X) sum(X.^2,2);
opts = struct('seed',0,'particles',7,'max_iters',5);
a = cpso.minimize(fn,[-1 -2],[3 4],opts);
opts.vectorized = true;
b = cpso.minimize(fn,[-1 -2],[3 4],opts);
checkClose(tc,a.history,b.history);
end

function testTies(tc)
opts = struct('particles',1,'max_iters',0,'c_c',0,'c_s',0);
a = cpso.minimize(@(x) 1,0,1,opts);
tc.verifyEqual(a.nfev,1);
opts.max_iters = 1;
b = cpso.minimize(@(x) 1,0,1,opts);
tc.verifyEqual(b.x,a.x);
tc.verifyEqual(b.history,[1;1]);
end

function testErrors(tc)
tc.verifyError(@() cpso.minimize(@sum,1,1),'cpso:Bounds');
tc.verifyError(@() cpso.minimize(@sum,0,1,struct('dt',0)),'cpso:Option');
tc.verifyError(@() cpso.minimize(@sum,0,1,struct('other',0)),'cpso:Option');
tc.verifyError(@() cpso.minimize(@(x) NaN,0,1),'cpso:Objective');
tc.verifyError(@() cpso.minimize(@(x) [1 2],0,1),'cpso:Objective');
end

function checkClose(tc,actual,expected)
tc.assertSize(actual,size(expected));
tc.verifyTrue(all(abs(actual(:)-expected(:)) <= 2e-12+2e-11*abs(expected(:))));
end
