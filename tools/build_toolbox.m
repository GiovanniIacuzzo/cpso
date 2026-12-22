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
% R2025b requires a numeric toolbox version. Give previews a separate
% identity so a stable 2.0.0 install is never treated as a downgrade.
identifier = 'f9c5b269-4bec-43e7-aa55-b2da09e39f64';
name = 'Continuous Particle Swarm Optimization';
toolboxVersion = version;
rc = regexp(version, '^(\d+\.\d+\.\d+)-rc\.(\d+)$', 'tokens', 'once');
if ~isempty(rc)
    toolboxVersion = [rc{1} '.' rc{2}];
    identifier = '2e3b2a1c-c6be-4b79-9f98-551c01a1cc56';
    name = [name ' (Release Candidate)'];
end
opts = matlab.addons.toolbox.ToolboxOptions(stage, identifier);
opts.ToolboxName = name;
opts.AuthorName = 'Giovanni Giuseppe Iacuzzo';
opts.Summary = 'Serial CPSO with the analytic step of Orlando and Ricciardello.';
opts.ToolboxVersion = toolboxVersion;
opts.ToolboxMatlabPath = {stage};
opts.OutputFile = fullfile(out, ['cpso-' version '.mltbx']);
matlab.addons.toolbox.packageToolbox(opts);
end
