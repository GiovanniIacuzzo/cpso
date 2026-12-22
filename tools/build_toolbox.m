function build_toolbox()
%BUILD_TOOLBOX Build a local MATLAB toolbox from a clean staging directory.
root = fileparts(fileparts(mfilename('fullpath')));
version = strtrim(fileread(fullfile(root,'VERSION')));
out = fullfile(root,'dist');
if ~isfolder(out), mkdir(out); end
stage = tempname;
mkdir(stage);
cleanup = onCleanup(@() rmdir(stage,'s')); %#ok<NASGU>
copyfile(fullfile(root,'matlab','+cpso'), fullfile(stage,'+cpso'));
for name = {'LICENSE','NOTICE','CITATION.cff'}
    copyfile(fullfile(root,name{1}),stage);
end
opts = matlab.addons.toolbox.ToolboxOptions(stage, ...
    'f9c5b269-4bec-43e7-aa55-b2da09e39f64');
opts.ToolboxName = 'Continuous Particle Swarm Optimization';
opts.AuthorName = 'Giovanni Giuseppe Iacuzzo';
opts.Summary = 'Serial CPSO with the analytic step of Orlando and Ricciardello.';
opts.ToolboxVersion = version;
opts.ToolboxMatlabPath = {stage};
opts.OutputFile = fullfile(out, ['cpso-' version '.mltbx']);
matlab.addons.toolbox.packageToolbox(opts);
end
